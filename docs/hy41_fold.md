# A live residual update for Hy4.1 Flash

**The best live schedule saved 0.156 ms per speculative GPU graph, about
0.45% of the step.** It won eight of eight paired sweeps against native.
The split mixer alone and the combined schedule tied on whole replies
at about 66.15 decode tokens/s, up from 65.92 in their common boot. The first
proposal, starting the sum of squares on arriving chunks, lost eight
of eight. The gain came from moving independent reads off the path
between the attention sum and the next expert.

The [follow-up on the opening side](hy41_opening.md) tests the
earlier expert output gather and then combines the two changes that
worked independently.

This is a Hy4.1-specific diagnostic on four GB10s. The
[ordinary deployment](../deploy/cluster_hy4.1-flash_bf16_w4.example.json)
is unchanged. All schedules compute the real attention output, perform
all 239 exchanges and use live inputs. The earlier
[recorded-input experiment](hy41_issue.md#compare-at-the-same-speculative-position)
saved 0.263 ms on average. The split mixer alone saved 0.106 ms.
With the input reader advanced, the live gain is about 59% of the
earlier effect, 7% of the estimated 2.16 ms gap in the 28 tested
sliding intervals and 2.7% of the 5.8 ms gap across a step. These
ratios give scale.
A change in elapsed time alone says nothing about the bytes read.

## Tests and decision rule

Keep one client, the ordinary early expert schedule and adaptive
depth-three DFly. The cold code request has 62 input tokens and 100
outputs, 99 committed in 43 decode steps. Each reply has 43, 29 and 10
proposals with 33, 17 and 6 accepts. Check the actual reply, every
graph width and cursor advance against the release and wire references.
Every timed step includes verification and the next draft. Across
25 retained TP4 boots all 306 cold requests matched the prompt, reply,
token counts, proposal and acceptance counts. These repeats measure
timing stability on a single workload.

Use two conditioning replies and four sweeps of four replies. In each
sweep every speculative position sees every schedule once. Switch
schedules between steps within each reply, then repeat in a fresh boot
rotating the other way. Compare equal positions within a sweep. Use
local GPU timestamp differences only. Attribute any gap between two
steps to the first one before regrouping. Exclude reply boundaries.
GPUs, layers and steps share work, so count sweeps as the repeats.
Require improvement through the next expert and on the entire step.
Use whole replies with one schedule for engine rates.

Each numerical boot compares 1,786,512,000 16-bit words against its
native arm. In addition to the five exchanges, gate and query outputs,
routing weights, IDs and all 41 ordered expert lists, compare all four
updated BF16 streams, the normalized input and every bit of the eight
FP32 mixes and four post gates. The live code reply exercises 14
two-row, 19 three-row and 10 four-row steps. Graph capture also includes
the one-row case. The separate local check covers all four widths.

## Test the arrival hypothesis

The [receive kernel](../tools/hy41/fold_kernel.cuh) uses one block per
3,072-element row. A chunk carries 248 BF16 values. Stage each chunk
once. Prove a boundary chunk independently in both rows using the same
generation, index, payload checks and rank order as the ordinary
transport. Keep the sender immutable. Preserve the original ready and
completion records. Never spin on an unscheduled block.

* **Row** delivers out of place and keeps the original residual kernel.
* **Fused** consumes the row in shared memory after the last proof.
* **Stream** also assigns eight warps to the first 1,536 elements.
  A block-scoped CUDA barrier joins just the prefix producers and
  those eight readers. Each producer participates even on failure.
  Tail warps can still receive independent chunks. On success the
  readers accumulate the first six of each lane's 12 terms. Finish
  the original FP32 accumulation and shuffle trees after the last
  proof. Keep all BF16 rounding points.

The hypothesis was that the partial sum could start sufficiently early
to offset the cost of exposing progress. In a separate clocked rotation
the first and last proofs were 2.188 µs apart on average across 14,000
rows. A representative warp finished the prefix before the last proof
on 38.16% of rows. Its mean lead, including late finishes, was only
0.070 µs. The full norm depends on every chunk. In the two unclocked
boots the prefix saved 0.169 and 0.144 µs after delivery against Fused.
The exchange itself changed by +0.017 and +0.094 µs. Stream beat Fused
in seven of eight whole-graph sweeps. Of the 0.043 and 0.022 ms saved,
0.031 and 0.018 ms came from outside the changed windows. Even the Row
control with the original residual cost 0.109 and 0.078 ms per graph
against native.
The small gain from starting early could not cover the cost of
changing the receive grid and data path.

### Separate the cost of publishing progress

The original transport has one host record per eight chunks. Assigning
one block per row leaves some blocks with two records. In Stream, the
time from the last proof to the first norm was 3.17 µs on one-record
rows and 7.17 µs on two-record rows. Position and row count could also
affect this comparison. Keep the same streaming grid and the same
records, varying which lanes perform the system releases.

In the serial repeat those times were 3.19 and 7.28 µs. Issuing the
two completion notices in parallel brought them to 3.33 and 3.45 µs.
Some time shifted to the next calculation. On two-record rows the
time from last proof through output fell from 19.23 to 17.46 µs.
In a separate unclocked boot that change saved 1.53 µs after delivery
and 0.039 ms per graph. Parallelizing the ready notices too saved
0.96 µs in the sum itself. Only 0.48 µs per site remained through
the next expert. The resulting 0.013 ms saving across 28 sites was
offset by a 0.020 ms increase elsewhere. The whole-graph penalty
against native was 0.162 ms for serial notices, 0.123 ms for parallel
completion and 0.129 ms for both. All three still lost in all four
sweeps. This control used one rotation direction.

## Keep the exchange and split the mixer

The [native residual](../src/models/hy41/kernels.cu) already prefetches
384 KiB of FP32 mixer weights into L2. One 1,024-thread block per row
then reads those weights and computes eight dot products. The
[split kernel](../tools/hy41/split_mixer.cuh) uses eight 256-thread
blocks per row, one per dot product. Each block reproduces the same
residual update. The last block to publish its gate owns the collapse,
post gates and in-place residual write. A device acquire/release
counter orders the old reads before that write. Other blocks can
retire immediately. This trades repeated reads and arithmetic for
independent work during the exchange.

**Late** keeps the L2 prefetch. **Early** reads each lane's 48 weights
into registers before the programmatic wait. **TwoDots** pairs two
products per block, with 96 weights per lane. Early saved 2.89 and
3.02 µs after delivery against Late, but it still lost to native.
Inspecting the machine instructions showed additional loads after
the first normalization barrier.

**Gains** also loads both sets of 12 normalization weights and the
mixer scale and bias before the wait. **Streams** additionally reads
the 48 old residual elements and four post gates alongside the 12 live
inputs after the wait. The graph writes those values, so they must
stay behind the dependency. There is no need to wait for the first
normalization to read them.

| Unclocked code per lane | Global loads before wait | From wait to first barrier | Later unconditional global loads | Registers | Blocks per SM |
|---|---:|---:|---:|---:|---:|
| Early | 48 | 12 | 78 | 127 | 2 |
| Gains | 74 | 12 | 52 | 128 | 2 |
| Streams | 74 | 64 | 0 | 179 | 1 |

These are static counts of unpredicated global loads in the GB10
machine code. The last block still reads the published gates. None
of these three kernels spills to local memory. The largest register
footprint had the best end-to-end timing.

## Follow the work into the next expert

All changes below are relative to native in the same boot. Each cell
shows the two rotation directions. Negative is faster. The first
column runs from the last internal attention delivery stamp to entry
of the following input gather. The next two start at the preceding
low gather delivery. The expert window ends at the next latent
exchange entry. This includes the attention output, the sum, residual,
input projection, input gather and next expert. The 28 windows are
disjoint.

| Schedule | After delivery µs | To input gather µs | Through next expert µs | Graph ms |
|---|---:|---:|---:|---:|
| Row | +2.47 / +2.43 | +3.27 / +2.78 | +3.42 / +2.74 | +0.109 / +0.078 |
| Fused | +4.64 / +4.64 | +5.73 / +5.59 | +6.46 / +6.27 | +0.217 / +0.217 |
| Stream | +4.47 / +4.50 | +5.62 / +5.61 | +6.05 / +6.13 | +0.174 / +0.195 |
| Late | +3.55 / +3.85 | +3.47 / +3.77 | +3.22 / +3.44 | +0.079 / +0.080 |
| Early | +0.66 / +0.83 | +0.69 / +0.92 | +0.62 / +0.70 | +0.025 / +0.035 |
| TwoDots | +2.11 / +2.21 | +2.19 / +2.41 | +2.55 / +2.57 | +0.072 / +0.070 |
| Early, repeated | +0.59 / +0.56 | +0.78 / +0.90 | +0.57 / +0.67 | +0.021 / +0.009 |
| Gains | −2.97 / −3.15 | −2.89 / −2.97 | −2.84 / −2.78 | −0.052 / −0.076 |
| **Streams** | **−5.01 / −5.28** | **−4.90 / −5.16** | **−4.26 / −4.44** | **−0.087 / −0.124** |

Streams saved 5.146 µs after delivery per site on average. The
attention output and sum cost 0.117 µs more, the input gather cost
0.467 µs more and the expert cost 0.212 µs more. The remaining
4.350 µs across 28 sites saved 0.122 ms. The rest of the graph cost
0.016 ms more. The mean graph fell from 34.991 to 34.885 ms. Savings
ranged from 0.035 to 0.198 ms per sweep. Including the gaps between
graphs left a 0.104 ms saving per step. Through the next expert the
two-, three- and four-row cases saved 2.31, 5.20 and 5.59 µs per site.

## Check entire cold replies

As a separate test, use each schedule throughout a reply, four times
each in balanced order after conditioning. The steady stream of steps
inside a reply now uses one implementation. Use the engine's decode
time and count the committed tokens during decode. Report median cold
prefill separately. These are private diagnostics on one repeated
request. Other prompts or levels of concurrency could change the result.

| One client, DFly enabled | Decode tokens/s | Cold prefill s | Engine ms/step |
|---|---:|---:|---:|
| Native | 66.025 | 0.19985 | 34.8703 |
| Early | 65.931 | 0.19965 | 34.9203 |
| Gains | 65.910 | 0.20145 | 34.9314 |
| **Streams** | **66.260** | 0.20035 | 34.7471 |

All four sweeps favored Streams over native by 0.028, 0.149, 0.181
and 0.135 engine ms per step. The observed gain was 0.36% in decode
tokens/s. The intermediate Gains schedule changed sign between the
two designs of the timing test. Retain the within-reply comparison
to separate local effects from between-reply drift.

## Check the profiler

In-kernel clocks can change register use. The Early kernel used
127 registers per thread and two resident blocks per SM without clocks.
Adding clocks changed that to 80 registers and three blocks. In that
build the final row completed 17.79 µs after delivery, later than
Late at 15.58 µs. The timing order reversed. Use internal milestones
for locating work and the unclocked sweeps for decisions.

A separate CUPTI build uses the unclocked mixer kernels. Check the
encoded instructions, every launch and every dependency against the
captured graph. Each of the two boots had 470,514 activities per GPU.
Fit the GPU and CUPTI clocks using all 239 exchanges in each step. The
largest feasible offset range was 1.80 µs wide. Use its midpoint for
cross-clock comparisons. Times between kernel exits use CUPTI alone.

| One traced sweep, µs | Residual exit after delivery | Input projection exit after delivery |
|---|---:|---:|
| Native, first boot | 13.79 | 36.70 |
| Late | 16.64 | 39.81 |
| Early | 13.47 | 36.54 |
| TwoDots | 15.69 | 38.28 |
| Native, second boot | 13.82 | 36.63 |
| Early, repeated | 13.47 | 36.45 |
| Gains | 8.21 | 33.07 |
| Streams | 6.95 | 31.54 |

The first trace restored the order seen in the unclocked sweeps.
In the second, 5.09 µs of the 6.87 µs head start survived the projection.
The next input reader was still running when the residual finished
more often for Streams. The reader and the projection can both run
before all the weights are in L2. Reader completion is insufficient
to identify which individual loads had to wait.

| Verification rows | Native reader still running | Streams reader still running | Native projection exit from residual exit, µs | Streams projection exit from residual exit, µs |
|---|---:|---:|---:|---:|
| 2 | 37.76% | 82.72% | 22.71 | 26.04 |
| 3 | 19.60% | 60.29% | 22.67 | 23.63 |
| 4 | 10.71% | 52.50% | 23.20 | 24.39 |

## Move the weight reader independently

Cross the residual change with a single edge change. Free the first
feed-forward input reader after the attention value stage, ahead of
the output projection. Preserve the previous reader dependency,
router branch, every join, and the exact reads. **Advance** does this
on native. **Combined** does it with Streams. Include all costs back
to the low gather delivery.

| Change | After delivery µs | Through next expert µs | Graph ms |
|---|---:|---:|---:|
| Streams vs native | −4.94 / −5.03 | −4.46 / −4.51 | −0.104 / −0.130 |
| Advance vs native | −0.83 / −0.85 | −0.29 / +0.09 | −0.007 / −0.002 |
| Combined vs Streams | −3.57 / −3.56 | −1.84 / −2.16 | −0.029 / −0.050 |
| **Combined vs native** | **−8.51 / −8.60** | **−6.30 / −6.67** | **−0.133 / −0.180** |

Advancing the reader with Streams cost 1.57 and 1.56 µs in the
preceding attention region but saved time through the next expert
in all eight sweeps. The additional saving survived in seven of
eight complete graphs. Against native, Combined saved 0.044 to
0.244 ms per graph, with the mean falling from 34.960 to 34.804 ms.
The 28 windows saved 0.182 ms and work outside them cost an extra
0.025 ms. Including the gaps left a 0.157 ms saving per step.

A third CUPTI boot verified that the launch moved. With two rows,
the reader started 0.70 µs after attention output exit with Streams
and 14.17 µs before it with Combined. The fraction of readers
finishing after the residual fell from 75.89% to 20.85%. The input
projection finished 25.58 and 22.54 µs after the residual, respectively.
With three and four rows the fractions fell from 45.21% to 5.31% and
35.71% to 2.50%. Attention sum times in this instrumented boot ranged
from 27.30 to 37.00 µs by schedule. Use this trace for ordering and
the paired, unclocked runs above for the net effect.

### Repeat the four combinations over whole replies

| One client, DFly enabled | Decode tokens/s | Cold prefill s | Engine ms/step |
|---|---:|---:|---:|
| Native | 65.923 | 0.19970 | 34.9244 |
| Streams | 66.152 | 0.20005 | 34.8035 |
| Advance | 65.854 | 0.20025 | 34.9610 |
| Combined | 66.151 | 0.20145 | 34.8041 |

The two split schedules tied on this test. Both beat native in all
four sweeps. Relative to Streams, Combined saved 3.58 µs after
delivery but the attention region cost an extra 1.88 µs. Including
the sum left 1.69 µs. The gather saved 0.69 µs and the next expert
cost an extra 1.48 µs. Only 0.90 µs per window survived, or 0.025 ms
across the 28 windows. The other 183 exchanges cost an extra 0.011 ms
and the remaining intervals cost an extra 0.015 ms. The second sweep
alone lost 0.149 ms per graph. Keep all four sweeps.

The split calculation has the stronger evidence across both kinds of
comparison. Advancing the reader consistently helps the immediate
consumer. A whole-reply throughput advantage over Streams is still
unresolved.

As a sensitivity check, drop each of the four whole-reply sweeps in
turn and average the three remaining paired engine times per step.
Streams still saves 0.104–0.155 ms in the first boot and 0.106–0.143 ms
in the second. For Combined relative to Streams the range goes from
a 0.048 ms saving to a 0.041 ms loss. These ranges measure dependence
on a single sweep. All reported rates use every sweep.

## Check the bytes behind the rate

A separate whole-reply boot sampled L2 read-miss sectors every 20 µs
on all four GPUs. Align the two pulse trains for every reply and
integrate from entry of the first verifier through exit of the last
draft, including the gaps between steps. Use the unsampled whole-reply
engine times above as denominators. Sampled and unsampled runs had
identical workloads. The calculation assumes the profiler does not
change traffic materially.

| Comparison | Schedule | L2 read misses MB/step per GPU | Estimated GB/s per GPU |
|---|---|---:|---:|
| Mixer | Native | 6,874.78 | 197.15 |
| Mixer | Early | 6,886.11 | 197.19 |
| Mixer | Gains | 6,886.00 | 197.13 |
| Mixer | Streams | 6,885.87 | 198.17 |
| Input reader | Native | 6,875.85 | 196.88 |
| Input reader | Streams | 6,887.49 | 197.90 |
| Input reader | Advance | 6,876.48 | 196.69 |
| Input reader | Combined | 6,887.96 | 197.91 |

This is a read-miss proxy. Combined reached 84.6% of the 234 GB/s
continuous-read reference on this metric. Holding the native byte
count fixed gives 197.56 GB/s for both split schedules in the input
reader comparison. In the first comparison, Streams added 11.09 MB
of counted misses per step, close to one copy of all 28 mixer
matrices, 11.01 MB.

Holding traffic fixed also puts the gain in whole-step terms. Reading
the native 6,875.85 MB at 234 GB/s would take 29.384 ms. In this boot
the difference from that reference went from 5.540 ms to 5.420 ms
with Streams. That closes about **2.2%** of this particular difference.
The earlier 5.8 ms estimate used a different byte count and run.

### Calibrate the counter on known traffic

The ordinary mixer uses `prefetch.global.L2`, which compiles to
`CCTL.E.PF2`. The early register path uses demand loads. Test the
same read and read-miss metrics on one idle GB10 using 4,096 disjoint
384 KiB inputs, or 1,610,612,736 bytes per pass. In the two-pass
cases consume each input immediately after the first kernel on the
same stream. Reverse the order of the four cases and idle control
in a second pass. Use separate 700 ms windows at 100 µs and subtract
the mean idle counts. Each sector contributes 32 bytes.

The first probe's unused demand loads disappeared in the machine code.
Discard that probe. The [corrected worker](../tools/hy41/fold_traffic.cu)
uses all loaded words in a checksum and verifies it before measurement.
Check for both the 128-bit global load and the prefetch instruction.
The [runner](../tools/hy41/spec_fold_traffic.py) rejects a demand-only
miss count more than 5% away from the known input size.

| Operation | Read bytes per input byte | Read-miss bytes per input byte |
|---|---:|---:|
| Demand | 1.0109 | 1.0053 |
| Prefetch | 0.0072 | 0.0043 |
| Demand then demand | 2.0203 | 1.0094 |
| Prefetch then demand | 1.0187 | 0.0104 |

The follow-up load reached data already in cache. Almost none of the
first fills appeared in the read-miss metric. Applying the measured
difference between Demand and Prefetch then demand to one copy of the
28 matrices predicts 10.95 MB of extra counted misses. That explains
the scale of the 11.09 MB change without assuming additional physical
traffic. The calibration cannot determine exactly how many prefetched
lines survived during real inference.

The native trace has 79 of these mixer grids at each scalar width.
Even if a full copy per grid went uncounted, that would be 31.06 MB
per step or 0.89 GB/s at the observed native time. This particular
blind spot cannot explain the remaining gap. The calculation is
specific to these mixer grids and does not correct other sources of
traffic. Keep the elapsed-time result separate from the read-miss
estimate.

## Reproduce the live comparisons

Follow the [scalar diagnostic procedure](hy41_speculative.md#running-the-experiments-after-a-scheduling-change)
and the [recorded wire reference procedure](hy41_execution.md#reproduce-the-diagnostics).
Use the same deployment and binaries on all ranks. Run one world at a
time. Use a fresh directory for every boot. Keep the release reply,
the wire reference, process snapshots before and after the requests,
and the cold replies in `series.json`. Use the same cold code prompt
with 100 output tokens and no warm request. Require zero cached tokens.

```sh
cmake --build "$build" --target hy41_spec_fold hy41_spec_fold_trace hy41_fold_check
"$build/hy41_fold_check"
compute-sanitizer --tool memcheck --error-exitcode 3 "$build/hy41_fold_check"
compute-sanitizer --tool synccheck --error-exitcode 3 "$build/hy41_fold_check"
compute-sanitizer --tool racecheck --error-exitcode 3 "$build/hy41_fold_check" --handoff
compute-sanitizer --tool racecheck --error-exitcode 3 "$build/hy41_fold_check"
python3 -B -m unittest discover -s tools/hy41
```

The [local GPU check](../tools/hy41/fold_check.cpp) constructs the
three peer rings with real chunk trailers. Compare the native sum and
residual bitwise at widths one through four for each rank, including
all clock variants. Check block record coverage and inject a stale
generation, incorrect index and damaged payload into the first chunk
shared between two rows. Require the expected failure records and
no delivery of failed rows. Both memory and synchronization checks
reported zero errors. All 13 selected Hy4.1 and bus regression
tests and all 181 Python diagnostic tests passed.

Racecheck flagged the shared-memory handoff in an earlier streaming
implementation that used a ready bitmask. Exclude the seven fold and
publication boots that used it. With the explicit CUDA barrier,
both the focused one-row test and the full local suite reported zero
hazards, including the fault cases. The split kernels have identical
instruction encodings before and after the change.

NVCC emits warning 20054 for the shared barrier declaration. The
kernel initializes it explicitly on thread zero. In all six streaming
kernels, including the clocked versions, the GB10 instructions show
`SYNCS.EXCH.64` and a full block barrier before the first arrival.

Use `hy41_spec_fold` with `DGPP_HY41_BURST_STEPS=43`,
`DGPP_HY41_INTERVAL_ALL=1` and one `DGPP_HY41_ISSUE` mode.

| Mode | Schedules in order after native |
|---|---|
| `fold` | Row, Fused, Stream |
| `publish` | Serial, Done, Both |
| `split` | Late, Early, TwoDots |
| `prepared` | Early, Gains, Streams |
| `feed` | Streams, Advance, Combined |

* Run six replies with `DGPP_HY41_INTERVAL_CHECK=1` for the numerical
  audit. Use the same binary for 18 replies without the audit.
  Set `DGPP_HY41_ISSUE_CROSS=1` for the forward rotation and `-1`
  for the reverse. Leave it unset for whole replies.
* For internal milestones run six replies with
  `DGPP_HY41_FOLD_CLOCK=1` alone in addition to the three common
  settings. This applies to the first four modes. For CUPTI, instead
  use the `hy41_spec_fold_trace` build for six replies without clocks,
  audit or step rotation in the split, prepared or feed mode.
* For the prepared and feed counter runs use the
  [pulse-aligned collection method](hy41_projection.md#measure-read-misses-in-each-speculative-interval)
  with `DGPP_HY41_TRACE_STEPS=43`, 18 whole replies, a 20 µs period
  and one file per rank. Pass the paths in rank order and the matched
  unsampled directory. Keep the clocks and audit disabled.

```sh
python3 -B tools/hy41/spec_interval.py "$timing" --reference "$release" \
  --wire "$wire" --audit "$audit"
python3 -B tools/hy41/spec_fold.py "$clocked" "$release" "$wire"
python3 -B tools/hy41/spec_issue_trace.py "$trace" "$release" "$wire"
python3 -B tools/hy41/spec_interval.py "$sampled" --reference "$release" \
  --wire "$wire" --audit "$audit" --unsampled "$whole" --counters "${counters[@]}"
```

For independent builds, save `cuobjdump --dump-sass` for the private
bus object in each. Both current targets link the same object. Inspect
the load locations and compare the instruction encodings with the
[GB10 checker](../tools/hy41/spec_fold_sass.py).

```sh
python3 -B tools/hy41/spec_fold_sass.py "$timing_sass" --trace "$trace_sass"
```

For the local counter calibration use an idle GB10. Build the
[collector](../tools/hy41/collect_l2.cpp) with the same CUDA and CUPTI
versions as the sampled inference run. The last arguments form the
collector command. On a machine requiring elevated counter access
only the collector needs that privilege.

```sh
nvcc -std=c++20 -arch=sm_121a -O3 -Isrc tools/hy41/fold_traffic.cu -o "$probe"
python3 -B tools/hy41/spec_fold_traffic.py "$probe" "$new_directory" "$collector"
```

## Provenance

The base revision was `a629f38ec83f09f49ba81f27b8e03bfd8fb46b9e`
with local changes. SHA-256 prefixes identify the source manifest
and executable at build time. The source manifest covers tracked and
non-ignored untracked sources, build files, deployment templates, tests
and Hy4.1 tools. Local probe manifests cover their probe and collector.
Each world ran alone on an idle fabric. Require the recorded binary
and zero process swap on all ranks before and after requests, plus
four identical operation streams at shutdown. Production remained
stopped throughout the diagnostics.

| Diagnostic | Source manifest | Executable |
|---|---|---|
| Release reference | `4f1ecdbdb6860c51` | `3359577c7414a07d` |
| Wire reference | `89a0abd96b8330ce` | `9c5879cd0bcfa8b2` |
| Fold and publication | `b3f35c8cf3358f8b` | `1722edf0f319fbd2` |
| Split | `fa77f74961fe992f` | `7377d338ae994784` |
| Prepared and its sampled comparison | `2289dcaa9ce38a30` | `8ee3300e5831aa4a` |
| Split and prepared CUPTI | `821bafb119fd5392` | `5567df6bc4b72b72` |
| Local GPU check | `b3f35c8cf3358f8b` | `50ea6c73f1bd4f6d` |
| Input reader timing | `a9f01aba84a181ac` | `515c7504e42dee1b` |
| Input reader CUPTI | `a9f01aba84a181ac` | `4e259f79c504f874` |
| L2 sector collector | `c6be68444ff7ecd5` | `cfd0acf3a7a80bfb` |
| Local counter calibration | `bd97f80d73c58661` | `00ed73d2c3ba7f98` |
