# How much work can four GPUs overlap across Hy4.1 expert boundaries?

**The fastest schedule reached 66.86 decode tokens/s, up from 66.58.**
Its fixed-volume read estimate was 200.07 GB/s per GPU, 85.5% of the
234 GB/s continuous-read reference. Most of the improvement came
from letting the next layer read weights alongside the accumulation.
The [router test](#can-the-router-fetch-its-weights-during-the-residual-update)
explains why an earlier release on one branch can delay the other.
The [full-step breakdown](#which-parts-of-the-40-transitions-still-have-room)
locates about half the remaining difference between experts in the
two intervals that start with residual updates.
The [paired projection experiments](hy41_residual_pair.md) follow
those two intervals through the first expert calculation and test
the cost of starting the next weight reads later.
The [known expert pair experiment](hy41_expert_reads.md) measures
the end-to-end value of advancing those reads with exact knowledge
of the next two expert IDs.
The [reader overlap study](hy41_reader_overlap.md) separates the
costs of sharing the projection and gather, then checks a release
directly from the live router.
The [indexed study](hy41_indexed.md) extends the two parallel
readers to nine additional transitions and measures how much of the
gain survives both neighboring experts.

This experiment follows a single client on [four GB10s](../deploy/cluster_hy4.1-flash_bf16_w4.example.json).
Keep adaptive depth-three DFly, all 239 exchanges, the real experts,
verification and preparation of the next draft. Use the
[Parallel schedule](hy41_opening.md#measure-parallel-on-whole-replies)
as the control in each binary. Change the graph at all 28 ordinary
sliding-attention sites. Each GPU still has to produce and deliver
the same contributions in the same order.

## Start attention while the preceding experts finish

The last expert projection writes values needed by the ordered
accumulation. Two weight readers for the next layer also wait for
that accumulation. Neither reader needs its output. If this dependency
is expensive, starting those reads before accumulation should help.
If spare capacity exists while the last expert blocks run, starting
even earlier should help again.

The [graph replacement](../tools/hy41/issue_drain.cuh) moves just
the readers for the latent expansion and the low query. Together
they touch 2,949,120 bytes per site per GPU. Preserve the dependency
on the previous reader and the join before the attention gate.
Do not advance the sum or change any message. The three replacement
schedules use identical reader code. Only immutable loads precede
the dependency wait.

| Schedule | Earliest release of the two readers |
|---|---|
| Parallel | Original readers after ordered accumulation |
| Same | Replacement readers after ordered accumulation |
| Down | After the last expert projection, alongside accumulation |
| Drain | As soon as all blocks of that projection have launched |

### Check actual execution

Each row averages 4,816 observations across ranks, positions and
sites in a separate CUPTI capture. All times except duration are
relative to the end of the last expert projection. Negative numbers
mean the reader started while the projection was running.

| Schedule | Projection duration µs | Latent reader starts µs | Query reader starts µs | Accumulation ends µs | Sum starts µs | Gate reader starts µs | Gate product ends µs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Parallel | 132.84 | 3.90 | 3.93 | 2.70 | 3.06 | 34.13 | 157.36 |
| Same | 132.93 | 3.81 | 3.85 | 2.65 | 2.86 | 33.57 | 156.53 |
| Down | 133.03 | 1.03 | 1.06 | 3.23 | 3.35 | 31.09 | 154.65 |
| Drain | 135.11 | −10.41 | −10.21 | 6.06 | 6.63 | 24.37 | 150.39 |

Both Drain readers started early in every case. The projection
itself took 2.08 µs longer than Down and the subsequent sum started
3.28 µs later relative to projection completion. The gate reader
still started earlier. Kernel timestamps cannot tell which cache
lines arrived before use.

### Charge the expert for the overlap

Start at the **previous input gather exit** and continue through the
next input gather exit. This includes the expert that pays for early
admission. The windows are disjoint. Compare identical speculative
positions in four sweeps in each direction. Each cell shows forward
and reverse differences without profiling. Negative means faster.

| Change | Preceding expert µs/site | To low gather µs/site | To attention sum µs/site | Through input gather µs/site | Full graph ms/step |
|---|---:|---:|---:|---:|---:|
| Same vs Parallel | +0.29 / +0.27 | +0.43 / +0.42 | +0.38 / +0.45 | +0.38 / +0.70 | +0.028 / +0.016 |
| Down vs Same | +1.51 / +1.46 | −0.70 / −0.98 | −2.04 / −2.19 | −2.15 / −2.44 | −0.065 / −0.064 |
| Drain vs Down | +4.59 / +4.60 | +2.13 / +2.44 | −0.28 / +0.16 | −0.39 / +0.07 | −0.010 / −0.001 |
| Drain vs Parallel | +6.39 / +6.32 | +1.87 / +1.88 | −1.94 / −1.57 | −2.16 / −1.67 | −0.047 / −0.049 |

Drain beat Parallel in all eight sweeps. Down beat Same in seven.
Drain beat Down in four. The first release change paid for itself.
The additional head start during the projection gave little further
benefit once we included the slower expert.

### Keep one schedule for the entire reply

| Schedule | Decode tokens/s | Cold prefill s | Engine ms/step |
|---|---:|---:|---:|
| Parallel | 66.579 | 0.20020 | 34.5802 |
| Same | 66.671 | 0.19910 | 34.5326 |
| Down | 66.811 | 0.19985 | 34.4605 |
| Drain | 66.856 | 0.19910 | 34.4372 |

Drain saved 0.033–0.279 ms/step over Parallel and 0.009–0.037 over
Down across the four whole-reply pairs. Down saved 0.060–0.084
over Same. The sign of Same against Parallel changed between the
whole replies and the within-reply rotations. Keep the control with
matching reader code when attributing the saving to a dependency.

## Account for the complete speculative step

The [distributed report](../tools/hy41/spec_distributed.py) assigns
each interval and its traffic once. It pairs a 20 µs counter capture
with unprofiled whole replies at identical positions on each rank.
Use each GPU's elapsed time between its first entry and last exit,
including the 42 gaps within a reply. The graph and engine timers
have different boundaries. Use the engine for decode speed. Profiling
increased Drain from 34.516 to 37.836 ms per GPU step, so none of
the decode rates use the counter run's clock.

The estimated gap subtracts the time to read each region's L2
read misses at the [continuous read reference](hy41_execution.md#account-for-the-whole-reply)
of 234 GB/s per GPU. This locates time to investigate. The reference
alone cannot establish how quickly the model can compute and
communicate. The counters omit writes.

| Region | Parallel ms | Gap ms | Drain ms | Gap ms |
|---|---:|---:|---:|---:|
| Opening | 0.876 | 0.318 | 0.876 | 0.318 |
| Experts | 16.525 | 1.055 | 16.678 | 0.959 |
| 28 sliding intervals | 9.882 | 1.643 | 9.608 | 1.613 |
| 9 indexed intervals | 2.367 | 0.729 | 2.354 | 0.717 |
| 3 longer intervals | 1.437 | 0.545 | 1.432 | 0.540 |
| End of target through verification | 0.686 | 0.066 | 0.686 | 0.066 |
| Draft through vocabulary head | 2.583 | 0.595 | 2.578 | 0.590 |
| Corrections and publication | 0.286 | 0.247 | 0.285 | 0.247 |
| Gaps | 0.019 | 0.018 | 0.019 | 0.018 |
| Total | 34.660 | 5.216 | 34.516 | 5.069 |

The apparent 0.274 ms gain in sliding intervals includes work moved
across the boundary. The experts cost 0.153 ms more. Their measured
traffic grew by 58.25 MB while sliding intervals lost 57.11 MB.
Across the complete step the change was just +0.88 MB. The 40
intervals between experts still account for 2.870 ms of the 5.069 ms
gap, or 56.6%. Moving every internal traffic boundary by ±5 µs
while preserving both endpoints gives 2.816–2.905 ms.

| Schedule | Read misses MB/step/GPU | Parallel MB / engine ms in GB/s | Parallel MB / GPU ms in GB/s |
|---|---:|---:|---:|
| Parallel | 6,889.83 | 199.24 | 198.78 |
| Same | 6,890.06 | 199.52 | 199.06 |
| Down | 6,890.21 | 199.93 | 199.48 |
| Drain | 6,890.71 | 200.07 | 199.61 |

Keeping the Parallel byte count fixed prevents extra traffic from
raising the estimate. On that basis Drain recovered 0.143 ms out of
5.137 ms of engine time above the reference, or 2.8%. Using the
earlier [native volume](hy41_opening.md#account-for-the-read-traffic)
of 6,874.73 MB instead gives 199.63 GB/s for Drain. These estimates
are workload rates. Measuring total DRAM traffic would require a
different counter.

### Which parts of the 40 transitions still have room?

Partition the same counter integral again by operation. Every run
includes 28 ordinary sliding intervals, nine indexed intervals and
three longer ones. Count the two extra exchanges and the intervening
work separately in the three longer intervals. The other five
boundaries are common to all 40. Combine the low gather with the
attention that follows. Combine the feed-forward input projection
and the gather that sends its result.

| Drain across all 40 | GPU ms/step | Miss MB/step | Gap ms | Gap at −5 / +5 µs |
|---|---:|---:|---:|---:|
| Expert sum through output delivery | 1.846 | 364.27 | 0.289 | 0.233 / 0.339 |
| Extra work and exchanges | 0.333 | 28.03 | 0.214 | 0.213 / 0.214 |
| Residual and low projections | 1.380 | 152.70 | 0.728 | 0.742 / 0.698 |
| Low gather and attention | 7.079 | 1,504.13 | 0.651 | 0.617 / 0.701 |
| Attention reduction | 0.832 | 123.33 | 0.305 | 0.319 / 0.281 |
| Residual, feed-forward input and gather | 1.924 | 290.15 | 0.684 | 0.692 / 0.672 |
| Between experts | 13.394 | 2,462.61 | 2.870 | 2.816 / 2.905 |

The two rows starting with a residual update take **24.7% of the
time and account for 49.2% of the difference**. Shifting the traffic
boundaries gives 47.1–51.0%. In the three independent Parallel
controls those rows account for 48.0%, 46.4% and 47.3% of the
difference. Both include concurrent work. The second
includes the router and the beginning of expert prefetch. The first
can include the much larger gate matrix reader. Each short region is
sensitive to which reads cross its boundaries. A faster implementation
must reduce the combined time through the neighboring expert as well.

## How much time coincides with one late GPU?

The shortest local exchange can belong to the last GPU to arrive.
The other GPUs spend part of the exchange waiting. Screen the 216
target exchanges at each step for a shortest duration at least
25 µs below the second shortest. For each candidate use the
[clock bounds](../tools/hy41/spec_bounds.py) from the neighboring
messages. Each target sender must enter before any receiver finishes.
Hold out the candidate. Allow 1 µs of error in a cross-GPU difference.
Require positive entry delay relative to the **latest** peer in both
the four- and eight-neighbor windows on each side where available.
The bounds assume stable clock offsets within each short window.

Then compare elapsed time on **all four GPUs** from the previous
exchange exit through this exit. Use graph entry for the first
exchange. For each event average the same schedule, speculative
position and exchange in the other sweeps that fell below the screen.
Subtract this average. Omit events without such a control. Sum
these disjoint time differences and divide by all 172 steps per
schedule. This association includes any other delays in the same
window. It cannot quantify a delay that recurs in every sweep.

| Parallel in the reader test | Screened | Latest by both bounds | Matched | Mean extra µs/event | Extra ms/step |
|---|---:|---:|---:|---:|---:|
| Forward | 179 | 174 | 158 | 43.71 | 0.040 |
| Reverse | 207 | 206 | 178 | 43.32 | 0.045 |
| Whole replies | 273 | 270 | 258 | 48.23 | 0.072 |

In the two rotations the 380 late arrivals out of 74,304 target
exchanges split 114, 64, 93 and 109 across the four GPUs. Of these,
202 were at the sum after expert work and 99 at the attention sum.
The affected GPU spent about 5 µs **less** than its peers across the
local pair even though the group took over 40 µs longer than usual.
The peer comparison alone misses the group delay.

For a check on displacement, exclude endpoints and cases with any
screened event one exchange to either side in any of the four sweeps.
In the 98 forward and 111 reverse cases left, the following pair took
3.97 and 3.52 µs longer than usual. The observed delays persisted
through that pair. The 25 µs screen leaves smaller imbalances and
common delays on all GPUs unpriced.

Repeat at 12.5 and 50 µs and include the three Parallel comparisons
from the router test below. Across those six timing boots, the
matched amounts range from 0.048 to 0.081 ms/step at 12.5 µs and
0.031 to 0.056 at 50 µs. The conclusion about this subset of
asymmetric delays is insensitive to doubling or halving the cutoff.

## Can the router fetch its weights during the residual update?

The second experiment starts from Parallel again. At the end of
attention, two branches consume the same normalized hidden state.
One computes the input projection for the next gather. The other
chooses experts. It needs a 512 × 3,072 BF16 matrix on every GPU.
If the router can read these 3 MiB while the residual mixer finishes,
the GPUs could select experts and start reading their weights sooner.
Require the trace to show actual overlap with the mixer and an
unprofiled saving through the following expert.

The [replacement router](../tools/hy41/issue_router.cuh) keeps four
warps per block and one expert per warp. Each lane reads twelve
16-byte vectors. Preserve the input layout, accumulation and
reduction order, sigmoid, bias, selection, routing tables and
all input dependencies. Only widths two through four change.

| Schedule | Router weights | Dependency on mixer | Registers per thread | Max blocks per SM |
|---|---|---|---:|---:|
| Parallel | Original kernel | Explicit release | 52 | 9 |
| Late | Load after wait | Explicit release | 56 | 9 |
| Early | Load before wait | Explicit release | 86 | 5 |
| Launch | Same kernel as Early | Last mixer block launched | 86 | 5 |

### What really overlapped

Neither Early nor Launch started the router before the mixer finished
in **any** of 4,816 observations per schedule. Its second parent,
the attention gate product, finished about 163 µs before the mixer
on average. It was already well ahead. The input projection ran first
in every observed case. Negative start times below mean that the grid
started before mixer exit. The product still has to wait for its inputs.

| Schedule | Input starts µs | Input span µs | Router starts µs | Router ends µs | Tables ready µs | Input ends µs | Gather ends µs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Parallel | −4.22 | 28.80 | 0.86 | 23.31 | 30.04 | 24.58 | 41.87 |
| Late | −4.16 | 28.80 | 0.88 | 23.71 | 30.41 | 24.63 | 42.11 |
| Early | −4.24 | 34.40 | 0.87 | 21.63 | 28.24 | 30.16 | 49.17 |
| Launch | 0.50 | 34.68 | 0.69 | 22.18 | 29.62 | 35.18 | 53.76 |

Two effects are visible. Changing Late to Early lengthened the
competing input grid by 5.60 µs. Changing only the router's incoming
edge from Early to Launch delayed **the other branch** by 4.74 µs,
with only 0.28 µs added to its duration. This isolates a change in
when the GPU began work. It does not identify the hardware scheduling
rule. The reader for the selected experts started 11.37, 20.60 and
23.78 µs before gather completion in Late, Early and Launch. This
increase in lead includes the gather finishing later.

### Did the next expert make up for it?

Start at latent sum entry and keep the following expert through
the next latent sum entry. The input column starts at attention
sum delivery and includes mixer completion. Compare both directions
of rotation at identical positions. Times here exclude profiling.

| Change | Input µs/site | Gather µs/site | Next expert µs/site | Full window µs/site | Graph ms/step |
|---|---:|---:|---:|---:|---:|
| Early vs Late | +5.70 / +5.66 | +1.57 / +1.78 | −2.95 / −3.08 | +3.90 / +4.64 | +0.101 / +0.151 |
| Launch vs Late | +10.24 / +10.31 | +1.22 / +1.39 | −3.15 / −3.51 | +8.14 / +8.23 | +0.217 / +0.217 |

Early and Launch each lost all eight sweeps against Late. Whole
replies gave the same result in all four paired sweeps.

| Schedule | Decode tokens/s | Cold prefill s | Engine ms/step |
|---|---:|---:|---:|
| Parallel | 66.575 | 0.20130 | 34.5826 |
| Late | 66.569 | 0.20165 | 34.5855 |
| Early | 66.292 | 0.20055 | 34.7302 |
| Launch | 66.097 | 0.20285 | 34.8326 |

The four schedules averaged 6,890.01, 6,889.89, 6,889.81 and
6,889.20 MB of L2 read misses per GPU step respectively. Extra
traffic across the whole step cannot explain the slowdown.
Compared with Late, Early moved about 30 MB out of expert time
and into the 28 sliding intervals. The expert time fell 0.079 ms
while the sliding intervals cost an additional 0.220 ms.

### Separate early reads from the compiled kernel

Moving source loads across a wait changed the instructions the
compiler issued. In the measured router build, Late issued six
128-bit loads before the first fused multiply-add. Early issued
sixteen. Their register allocations also differed. The timing loss
could have come from the different kernel even with no early reads.

Use a third comparison with the same Parallel control. Compile **one**
router with an optional extra wait. A uniform branch skips exactly
that wait. The twelve weight loads come next, then an unconditional
wait before reading the hidden state. The three replacement schedules
all use 86 registers and allow five resident blocks per SM. Verify
the same encoded instructions in both the trace and timing builds.

| Schedule | Mixer dependency | Extra wait before weights | Input vs Parallel µs/site, forward / reverse | Graph vs Parallel ms, forward / reverse |
|---|---|---|---:|---:|
| Hold | Explicit release | Yes | +5.88 / +5.81 | +0.134 / +0.056 |
| Read | Explicit release | No | +5.93 / +5.81 | +0.106 / +0.075 |
| Ready | Mixer completion | No | +5.96 / +5.83 | +0.098 / +0.087 |

Changing only the optional wait changed the input interval by
+0.048 and −0.001 µs in the two rotations. The loss persisted
even with the extra wait or full completion dependency. The trace
showed input grid durations of 34.37, 34.45 and 34.45 µs against
29.09 for Parallel. The input started 4.23–4.31 µs before mixer
exit on all three replacements. Hold and Read never started their
router early. The trace had one early timestamp each for Parallel
(12.768 µs) and Ready (0.032 µs) out of 4,816 per schedule.
The isolated 32 ns timestamp inversion on a completion dependency
remains unexplained. It provides no evidence of sustained overlap.

| Schedule | Decode tokens/s | Cold prefill s | Engine ms/step |
|---|---:|---:|---:|
| Parallel | 66.589 | 0.19845 | 34.5750 |
| Hold | 66.414 | 0.19840 | 34.6663 |
| Read | 66.467 | 0.19845 | 34.6384 |
| Ready | 66.391 | 0.19760 | 34.6785 |

Each replacement lost eight of eight rotations and three of four
whole-reply pairs against Parallel. The common cost follows the
compiled implementation. These controls separate that cost from
the extra delay on the launch-completion edge. They do not separate
the effect of register allocation from the burst of loads.

## How much time is available for expert reads?

The [route timing tool](../tools/hy41/spec_route_windows.py) walks
backward from each expert's input and route dependencies. It verifies
that the projection feeding the gather and the router share a mixer.
For every checkpoint compute the positive time from that grid's end
to the end of the input gather grid on the same GPU. Include all 41
experts. Report the first separately since it has no preceding expert.
Each schedule has 6,880 observations between experts, covering
40 sites, four GPUs and 43 speculative positions.

These columns are **nested windows** in ms/step per GPU. The first
would require knowing the routes immediately on mixer completion.
Selection supplies the IDs. The reader currently needs the tables.
The last column counts time between the table finishing and the
earlier of reader start and gather completion.

| Schedule and trace | From mixer | From scores | From selection | From tables | Before reader starts |
|---|---:|---:|---:|---:|---:|
| Parallel in reader test | 1.657 | 0.753 | 0.607 | 0.484 | 0.014 |
| Down | 1.652 | 0.748 | 0.603 | 0.482 | 0.014 |
| Drain | 1.661 | 0.756 | 0.611 | 0.488 | 0.014 |
| Parallel in router test | 1.652 | 0.747 | 0.601 | 0.478 | 0.014 |
| Late | 1.659 | 0.743 | 0.597 | 0.475 | 0.014 |
| Early | 1.856 | 0.998 | 0.854 | 0.733 | 0.014 |
| Launch | 1.990 | 1.115 | 0.945 | 0.827 | 0.014 |
| Parallel in the final control | 1.661 | 0.756 | 0.612 | 0.490 | 0.013 |
| Hold | 1.868 | 1.009 | 0.864 | 0.744 | 0.014 |
| Read | 1.856 | 0.996 | 0.852 | 0.732 | 0.014 |
| Ready | 1.890 | 1.027 | 0.882 | 0.761 | 0.014 |

With Drain, the expert reader was already running during 0.462 ms of
the 0.488 ms after table completion. The unused time before it started
was 0.01375 ms. Even dedicating the full 234 GB/s to that initial
delay would fit only 3.22 MB of additional reads per GPU step. The
entire table window would fit 114 MB at that rate, including existing
reads. The input projection and transfer also need resources.
Kernel overlap does not measure how much of the bandwidth each
kernel received.

Keeping those endpoints fixed, even giving a reader the IDs at
selection would add only 0.123 ms over the table window. Launch
created a much longer window by delaying delivery and ran slower.
This rules out a large saving from starting the existing reader
sooner after selection. A design that needs substantially more
time must change what it can fetch before selection or change
the producer itself. The estimates use a profiled execution and
do not bound a different dependency graph.

## Reproduce and validate

These are private proof-of-concept tests with a repeated cold code
prompt. Keep them separate from [deployment measurements](benchmarks.md).
Follow the [six-boot procedure](hy41_opening.md#reproduce-and-check)
with `DGPP_HY41_ISSUE=drain`, then `router`, then `admission` on
all four ranks. Set `DGPP_HY41_BURST_STEPS=43` and
`DGPP_HY41_INTERVAL_ALL=1`. Use `hy41_spec_fold` for timings and
`hy41_spec_fold_trace` for the timeline. Keep the fabric idle outside
the world under test. The operation stream, swap and binary checks
apply to every boot. The first two replies condition the schedules.
Each whole-reply rate uses four measured replies per schedule,
396 committed tokens in 172 decode steps. Cold prefill is the
median in seconds. Each of the two within-reply rotations compares
identical speculative positions over four sweeps.

All 252 cold replies across 18 boots had identical text. Each computed
all 62 input tokens and generated 100 tokens, including 99 committed in
43 decode steps. Acceptances by draft position were 33/43, 17/29 and
6/10. Each rank had zero process swap and the expected binary before
and after the requests. Operation streams matched on all four ranks
in every boot.

Check the storage instructions before timing. The first attempted
expert reader lost its loads during compilation. The replacement
preserves the native reader's conditional output after the wait.
The [instruction check](../tools/hy41/spec_handoff_sass.py) checks
the compiled reads on both sides of the wait and compares the two
builds. It also reports any local loads and stores. In the measured
readers there were none.

```sh
for target in hy41_spec_fold hy41_spec_fold_trace
do
  cuobjdump --dump-sass "$build/CMakeFiles/$target.dir/tools/hy41/spec_trace.cu.o" > "$tmp/$target.sass"
done
python3 tools/hy41/spec_handoff_sass.py "$tmp/hy41_spec_fold.sass" "$tmp/hy41_spec_fold_trace.sass"
python3 tools/hy41/spec_issue_trace.py --route-windows "$timeline" "$reference" "$wire"
python3 tools/hy41/spec_interval.py "$timing" --distributed --reference "$reference" \
  --wire "$wire" --audit "$audit"
python3 tools/hy41/spec_interval.py "$sampled" --distributed --reference "$reference" \
  --wire "$wire" --audit "$audit" --unsampled "$whole" --counters "$pm0" "$pm1" "$pm2" "$pm3"
```

Use the same release and wire references for all runs. Here
`timing` is a forward, reverse or whole-reply timing boot. Repeat
with `--arrival-us 12.5` and `--arrival-us 50` for the sensitivity
check. Use the four synchronized 20 µs counter files in rank order.
The sampled run supplies the bytes. Its whole-reply companion
supplies the unprofiled timestamps, including for the arrival analysis.

The numerical audit compared 2,432,640,000 16-bit words for Drain
and 2,518,656,000 each for Router and Admission. Both router audits
include both 512-element FP32 score arrays before selection. Zero
words differed. All 41 ordered expert lists matched the wire
reference. Numerical observers were disabled in the timing runs.
Each timeline matched 470,514 activities per GPU. None of the nine
unprofiled timing boots showed an increase in the GPU thermal
slowdown or software power cap counters.

The base revision was `a629f38ec83f09f49ba81f27b8e03bfd8fb46b9e`
with local changes. These are SHA-256 prefixes of the source manifest
at build time and of each measured executable.

| Experiment | Source manifest | Timing | CUPTI |
|---|---|---|---|
| Drain | `fcd720426e42ed18` | `98cad934b81b409c` | `28e188e228a48d3f` |
| Router | `246ee8599cf4e457` | `d7e1f03ed72fd769` | `5a0128ec4c04ceef` |
| Admission | `9ac6eeac17894680` | `9b3c49079c8ef601` | `9f1b8562a53482bb` |

The final diagnostic build matched the two measured Admission
executables byte for byte. Additional Python analysis reproduced
the saved timing and kernel reports for all three comparisons.
All 194 Python diagnostic tests and 11 selected Hy4.1 CTest cases
passed. The local GPU fold and fault checks and the kernel wait
audit also passed. The release executable was unchanged.
