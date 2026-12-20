# Ergo decode on four Sparks, 2026-12-18

The scheduler needed 15 fewer passes for the first chat reply after a
burst. Across matched passes, the residual kernels saved a median 0.30 ms.
In a separate comparison the down rotation saved 0.07 ms in that stage.
The up projection now writes its output directly into the activation
exchange, removing another 63 launches. The effect on the complete pass
is small compared with run-to-run variation.
On the full-size pool, Linux proactive memory compaction caused bursts
of long decode steps. With it off we saw zero large rank delays in 445
traced steps. See [the follow-up](#proactive-memory-compaction) for the
threshold and the comparison on the standard binary.

Expert projections still took 54% of a three-row pass and 73% of a
25-row pass. This profile explains the work behind a decode step. For
deployment throughput see [the benchmark results](../benchmarks.md).

## Scope and controls

We used the [four-rank 3.08 bpw v2 configuration](../../deploy/cluster_ergo_exl3-3.08bpw-v2_w4.example.json)
with its 4-bit English-code DSpark draft, seven proposed tokens, FP8 KV,
four live slots and two RoCE devices per rank. Eight clients queue behind
those four slots. A verify row is an input to the target model. It need
not produce an output token.

* Replay fixed greedy prompts in the same order, with the client threads
  started 2.5 ms apart and a 32 ms admission gather. Match prompt hashes,
  prompt lengths, output text, token counts and finish reasons. Verify the
  serving binary on every rank, unchanged PIDs through the run, zero process
  swap and four identical operation streams.
* For decisions across requests, keep the configured 589,824 tokens of KV
  and a 256-token reply limit. Compare the first reply after a change of
  load separately from the later replies. Use engine decode time only.
* For attribution, reserve 491,520 tokens of KV on all builds to leave room
  for the profiler. Use short C1 chat, C1 JSON, C2 JSON, C4 chat and C8 JSON
  probes, capped at 96 tokens each and 64 for C8. Trace individual CUDA graph
  nodes on rank zero. Match the graph launches to scheduler steps, then
  group by live requests and verify rows. Exclude the first replay of each
  probe, mixed prefill and padded slots from the kernel breakdown.
* Measure the collective boundaries separately on all ranks. Compare hardware
  sampling on and off with the same probes. Use CUDA events with the profiler
  off for kernel timing, and separate counter replays to diagnose stalls.

## How much verification is useful

The adaptive scheduler estimates committed tokens per millisecond. It
multiplies this rate by the marginal row cost to decide which draft prefixes
to verify. Two cases made useful prefixes unaffordable.

1. An eight-client math burst raised the estimated rate for a fresh chat
   request. Even the first scalar decision used the burst rate. Save the
   rate before the first batched step and resume it on the first **new**
   single request. The last request draining a batch keeps the batch history.
2. With two requests, progress balancing sometimes reduced one priority to
   the row price or lower. Even a perfect prediction then had no positive
   gain. When that request can still use a full draft block, rank both
   prefixes by confidence. Keep the remaining-token caps and retain
   balancing for a final partial block and for wider batches.

Both changes are confined to the adaptive, per-request schedule on four
Ergo ranks at depth seven. They leave sampling, the acceptance test and the
target arithmetic unchanged.

On the first chat reply after the math burst, the later archived binary
ran 143 passes for 255 decode tokens, with 52 passes verifying no draft.
The scheduler change took 128 passes, 16 with no draft. Total target rows
rose from 339 to 378. The extra rows were cheaper than another 15 trips
through the model. Decode time fell from 8,457 to 8,033 ms. Pricing each
pass at the pooled median for its slot and row count explains about 198 ms
of that 424 ms difference. The rest includes run-to-run variation. The
next two replies took 129 and 128 passes before the change and 128 each
afterwards.

For the first JSON pair after an eight-client JSON burst, both builds
ran 58 passes and 562 target rows. Two requests remained live for 55
passes before the change and 40 afterwards. The pair took 6,979 and
6,824 ms respectively. To examine the decisions, a separate build
recorded seven proposals, confidence scores and the next greedy token
at 19,125 positions across 75 prompts. Replay compared progress weighting
with confidence alone at each visited position. Of 132 draft positions
skipped by weighting on the original path, 122 would have matched. With
the guard, 13 of 17 skipped positions would have matched. These are
opportunities, and a token can appear in successive proposals.

This effect depends on request history. In particular the earlier JSON
pair after chat and four-client chat did not show a consistent speedup.
The scheduling observations above use the scheduler change in isolation.

## Inside the GPU pass

The following are means in milliseconds on rank zero with the scheduler
change alone. The trace accounted for 158 graph launches in five probes.
Each column selects a frequent shape. Headers show live requests × total
rows. A single client can use several shapes within a reply. Each interval
belongs to one category. Foreground kernels get the time they share
with prefetch. Concurrent foreground categories have a separate row.
The totals run from the first kernel start through the last kernel end.

| Stage | Chat 1 × 3 | JSON 1 × 8 | JSON 2 × 16 | Chat 4 × 10 | JSON 4 × 25 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Passes recorded | 40 | 14 | 10 | 14 | 8 |
| Expert up and down | 33.86 | 69.89 | 113.93 | 81.98 | 140.67 |
| All collectives, including draft | 9.04 | 13.45 | 17.11 | 14.00 | 22.92 |
| Dense projections and rotations | 5.35 | 5.48 | 6.41 | 5.59 | 8.26 |
| Vocabulary head | 3.49 | 3.55 | 4.27 | 3.56 | 3.59 |
| Routing, pack and combine | 2.81 | 3.82 | 5.46 | 4.34 | 6.70 |
| Residual, normalization and column placement | 2.07 | 2.24 | 2.51 | 2.41 | 2.05 |
| Attention, rotary and KV | 1.16 | 1.39 | 1.97 | 1.57 | 2.03 |
| Draft preparation, forward and selection | 3.71 | 3.77 | 4.37 | 4.56 | 4.58 |
| Embedding, verdict and other work | 0.09 | 0.13 | 0.19 | 0.13 | 0.19 |
| Prefetch alone | 0.75 | 0.68 | 0.56 | 0.68 | 0.35 |
| Concurrent foreground work | 0.03 | 0.03 | 0.05 | 0.03 | 0.03 |
| No kernel active | 0.30 | 0.38 | 0.53 | 0.41 | 0.64 |
| **GPU span** | **62.65** | **104.80** | **157.35** | **119.23** | **192.01** |

The prefetch kernels totaled 22.23 ms on the three-row pass. Only
0.75 ms ran alone. The trace leaves possible memory
contention during the overlap unresolved.

### Separating a change in work from slow passes

Across all 20 steps of the short two-client JSON probe, the archived
binaries used the same row and committed token counts. The ten fully occupied
16-row steps averaged 154.60 and 157.04 ms on the GPU. Of that 2.44 ms
difference, 1.33 ms came from the expert projections and 1.05 ms from
collectives. Across the 630 matched layers, the median up and down calls
were actually 1.1 and 2.1 µs faster on the later binary.

Slow calls clustered in time. Comparing each projection with the fastest
of the two archives and the scheduler build at that step and layer, two
passes on the later binary had 37 and 31 of their 126 projections more
than 10% slower. Both coincided with system memory reclaim on the head
node. Other slow clusters had no observed reclaim. Host counters were
sampled every 150 ms and cover the whole machine. They cannot assign a
specific stall to an individual kernel. We saw no serving-process swap.

## Where the pass waits

Each pass issues 275 collectives. The first embedding exchange, 66 folds,
63 activation gathers, 63 gathers of squared norms, 63 column gathers, the
sampling exchange and 18 draft exchanges account for all of them.
At three rows, rank zero spent 9.13 ms in these calls with detailed flags
enabled and hardware sampling off. The four rank means were 9.13, 8.65,
8.89 and 9.07 ms. Ranks work in parallel.

| Rank-zero collective | Median whole call (µs) | Median staging end to last flag (µs) | p95 whole call (µs) |
| --- | ---: | ---: | ---: |
| Activation fold | 33.1 | 21.3 | 77.9 |
| Expert up gather | 33.5 | 23.2 | 78.3 |
| Squared norms | 18.9 | 11.8 | 64.8 |
| Output columns | 18.3 | 11.3 | 25.8 |

The wait includes arrival skew between ranks, host progress and the wire.
Neither rail showed an increase in retransmission, congestion notification
or transmit wait counters during the probes. With GPU metrics sampled at
10 kHz the head rank's communication thread waited for CPU time for
8–11% of the interval, up from under 0.1%. The first-to-last collective interval
on 44 three-row passes rose from 63.06 to 69.28 ms. The increase in time
inside collectives accounts for most of that difference. We kept the
transport and CPU placement unchanged.

CUDA node tracing also changed the timing. The mean gap between graphs
on three-row chat was 871 µs with tracing. With only the collective
timestamps, the median time from the last collective ending to the next
one starting in C1 chat was 49 µs. This second interval also contains
the kernels outside the collective boundaries. Use it as an upper bound
for the normal gap on those probes.

## Expert throughput and stalls

On the three-row pass, the GPU sampler reported 70.3% active SMs, 16.7%
issue activity, 9.1% tensor activity and 12.9% compute warps in flight at about
2.53 GHz. These counters come from the slower, sampled run. Low issue
activity by itself does not measure memory headroom.

We separately timed the production slot kernels for three rows, eight
routes per row and 16 distinct routed experts using the layer 48 bit
widths, synthetic payloads and the four-rank tile layout. A streaming
read on the same GPU reached 234 GB/s (median of seven). Logical weight
bytes divided by CUDA event time gave 215 GB/s up and 223 GB/s down.
Read sectors missing L2 amounted to 61.36 and 62.25 MB for 60.82 and
61.87 MB of packed weights. These are estimates of traffic from counters
and payload sizes. The device did not expose a direct DRAM counter here.

The kernels used 48 registers per thread and 101,376 bytes of shared
memory, limiting residency to one block per SM. Barrier waits accounted
for 30.8% and 32.2% of active warp cycles in the counter replay. Long
scoreboard stalls accounted for 23.6% and 22.9%. Combining two tile
barriers in an isolated variant preserved the outputs. Across 21
alternating pairs per shape at 1, 3, 8, 16 and 25 rows, the median
combined time changed by at most 0.13%. The tile loop stays unchanged.

## Residual path

In the 2,207-kernel three-row graph, 128 branch merges, 129 norms and
63 column placements took about 2.1 ms in total. The small-row merge
reread the branch after the reduction. The existing wide kernel kept it
in registers, but the compiler interleaved loads and stores in its output
loop. Simply switching to that kernel made the three-row attention merge
and norm slower, from 6.27 to 10.72 µs.

The wide kernels now tell the compiler that writes to the residual and
normalized output cannot alias the inputs. The branch loads its gates and
forms the residual product independently of the RMS reduction. At width
8,192, a decode merge and the next normalization still use separate
launches. At 128 rows and above, the merge can normalize its output
in the same launch. Four equal 2,048-column shards are read
directly from the gathered buffer, saving one placement kernel per MoE
layer. The reduction order, FP32 rounding points and BF16 boundaries are
unchanged.

In 32 alternating pairs of 64-layer CUDA graphs at three rows, median
times per layer went from 2.56 to 2.15 µs for one norm, 6.27 to 5.34 µs
for the attention merge with its next norm and 4.77 to 3.71 µs for the
gathered merge including placement. The paired saving across these
operations was about 0.15 ms over 64 layers. The test compared the FP32
residual and BF16 outputs byte for byte at 1, 3, 6, 8, 10, 16, 25, 32,
48 and 64 rows.

### Four-rank check

The scheduler build and the residual build made the same 158 decisions by
live count, slots, rows and committed token count. All requests had
matching outputs. Excluding the first step of each probe, mixed steps
and padded slots left 150 paired graph launches. Each had 63 fewer
kernel launches. The combined time in the merge, column placement and
normalization kernels fell on 140 pairs, with a median saving of 0.30 ms.
The full GPU interval fell on 83 pairs, with a median saving of 0.33 ms.

| Probe | Live × rows | Residual path before → after (ms) | Full GPU span before → after (ms) |
| --- | ---: | ---: | ---: |
| C1 chat | 1 × 3 | 2.07 → 1.76 | 62.65 → 62.82 |
| C1 JSON | 1 × 8 | 2.24 → 1.94 | 104.80 → 102.92 |
| C2 JSON | 2 × 16 | 2.51 → 2.10 | 157.35 → 152.86 |
| C4 chat | 4 × 10 | 2.41 → 1.98 | 119.23 → 120.43 |
| C8 JSON | 4 × 25 | 2.05 → 1.95 | 192.01 → 189.93 |

The table uses the same interval accounting and shape means as the stage
breakdown. Across all 43 matched C4 chat passes, time in the modified
kernels fell by 0.26 ms on average while the full interval grew by
2.36 ms. Expert projections accounted for 1.41 ms of the increase.
The three largest slowdowns coincided with system memory pressure on
the head rank. Some passes also had longer collective waits without
measured memory pressure. The kernel saving is measurable, but these
short traces cannot establish a throughput gain for every workload.

## Check at the deployed KV capacity

With profiling off and the 589,824-token pool restored, we replayed the
same three single-client chat requests, three JSON pairs and three bursts
of eight math requests. We stopped after the next chat reply. All 34
outputs matched the archived runs. The following measurements cover only
the 255 decode tokens of that last reply. The first token came from prefill.

| Build | Passes | Without a draft verified | Target rows | Decode time (ms) |
| --- | ---: | ---: | ---: | ---: |
| Earlier archive | 141 | 49 | 339 | 8,257.0 |
| Later archive | 143 | 52 | 339 | 8,457.4 |
| Scheduler | 128 | 16 | 378 | 8,032.9 |
| Scheduler and residual kernels | 128 | 16 | 378 | 8,096.8 |

The residual build reproduced the scheduler's reduction in passes. Its
decode time was 4.3% lower than the later archive and 0.8% higher than
the scheduler build on this reply. The paired GPU traces above isolate
the smaller change in kernel time. Neither the scheduling replay nor the
profile is a replacement for a deployment benchmark.

## Activation exchange

### Down projection input rotation

On four ranks, one token contributes a 1,024-column piece for each of
eight routed experts and 2,048 columns for the shared expert on each
rank. A block rotates eight groups of 128 columns. Launching eight
blocks for each expert left half the blocks of each routed row with
no columns to rotate. The slot order already puts all shared rows first.
With contiguous rank runs we can launch eight blocks per shared row and
four per routed row, 40 blocks per token in place of 72. The same warp
routine does the arithmetic. Padding still leaves the destination
untouched. Other widths, mapped rank units and grouped prefill keep the
general path.

In the three-row counter replay, issued warp instructions fell from
357,888 to 147,840 and registers per thread from 32 to 20. In 100
alternating pairs of 16-launch graphs per size, median time per call fell
from 2.34 to 1.69 µs at three rows and 9.59 to 5.41 µs at 25 rows.
All output bytes matched at 1, 3, 6, 8, 10, 16, 18, 25 and 32 rows.
The CUDA regression test also uses the production slot sorter with holes,
checking the full output buffer through 64 rows.

On four ranks, all 16 replies and all 158 step decisions matched the
residual build. For the 150 paired passes, the 63 down rotations took
less time in 139 pairs. The mean fell from 0.729 to 0.620 ms per pass.
The median paired saving was 0.073 ms for rotation and 0.077 ms for the
full GPU span. Only 77 full spans improved.

| Probe | Live × rows | Passes | Down rotations before → after (ms) | Full GPU span before → after (ms) |
| --- | ---: | ---: | ---: | ---: |
| C1 chat | 1 × 3 | 40 | 0.474 → 0.421 | 62.82 → 62.45 |
| C1 JSON | 1 × 8 | 14 | 0.688 → 0.610 | 102.92 → 103.24 |
| C2 JSON | 2 × 16 | 10 | 0.892 → 0.868 | 152.86 → 156.85 |
| C4 chat | 4 × 10 | 14 | 0.754 → 0.656 | 120.43 → 118.84 |
| C8 JSON | 4 × 25 | 8 | 1.124 → 0.850 | 189.93 → 189.57 |

The table gives shape means. For C2, 2.64 ms of the 3.99 ms increase
came from the expert projections. At step 12, 45 of 126 projections
ran over 10% slower than their matched controls. The host sample spanning
that step recorded 67 memory compaction stalls. For C4 the projections
and collectives together saved 1.34 ms. The variation in these other
stages is larger than the rotation saving in both directions.

### Writing the activation buffer in the up projection

The original pack kernel took 0.11 ms per three-row pass and 0.24 ms per
25-row pass. It read the intermediate activations in expert order and
wrote them to the local rank's part of the exchange. The up projection
already knows each row's logical slot. Each token has nine slots but
occupies ten pieces of 1,024 columns because the shared slot is twice as
wide. Adding one piece per preceding token to the slot number gives the
destination. Each warp now writes its BF16 result there directly. This
removes 63 pack launches per pass and leaves the two BF16 rounding steps
of the up projection unchanged.

We compared the integrated projection with the original projection plus
pack in alternating pairs of 16-layer CUDA graphs. Inputs were synthetic
and used the same expert widths as the throughput test above. We timed
121 pairs per shape. Direct writes saved a median 1.23 µs per layer at
three rows, 3.02 µs at ten and 6.02 µs at 25. Output bytes matched for
all seven shapes (1, 3, 8, 10, 16, 25 and 32 rows). Direct writes were
faster in 784 of 847 pairs. The regression test also checks the complete
four-rank buffer including padding, other ranks' slots and a run that
requires the separate long-run launch. Compute Sanitizer reported no
memory errors in the Ergo kernel suite.

### Checking for a regression

We repeated just C2 JSON and C4 chat at the configured 589,824-token KV
capacity without node tracing. Each boot alternated the two probes three
times, with a 96-token limit per client. All 18 replies matched. With the
compact rotation, the sum of engine decode times rose from 7.50 to 7.68 s
for JSON and from 16.27 to 16.96 s for chat. All six trials were slower.
Each JSON pair followed the same sequence of steps on both boots. Two of
the three chat groups used different numbers of verification rows.
Host paging also increased on the second boot, even though all four
serving processes stayed at zero swap. These observations do not establish
what caused the slowdown.

To separate the effect of the code from differences between boots, we
compared four paths within a single running deployment. The two independent
changes were the compact rotation and the direct write described above.

For this diagnosis we held the scheduler rate at 0.040 tokens/ms and
allocated a smaller KV pool for the extra graph copies. Each group of
four identical requests or batches ran all four paths at every step,
varying their order by step. We checked the choices on each rank against
the timing records. We matched live requests, slots, row counts, accepted
tokens and output text. Twelve C2 JSON pairs, twelve C4 chat groups and
four C1 chat replies give 244 sets of four matched steps.

The first comparison used a 262,144-token pool and disabled unused nodes
in each CUDA graph. Mean step times were 109.57 ms for the original path,
109.44 ms with rotation alone, 109.36 ms with direct stores alone and
109.65 ms with both. The large differences between boots did not recur.

The second comparison removed unused nodes and reconnected the kernel
dependencies before instantiating each graph. It used a 131,072-token
pool and a different assignment of paths to steps. All four ranks agreed
on the path for all 976 steps and the same 76 replies matched in both
comparisons. The figures below are mean engine decode milliseconds per
step. The original path in this table includes the scheduler and residual
changes.

| Probe | Sets of four | Original | Rotation only | Direct write only | Both |
| --- | ---: | ---: | ---: | ---: | ---: |
| C1 chat | 52 | 59.08 | 59.06 | 58.87 | 58.84 |
| C2 JSON | 60 | 124.16 | 124.68 | 124.19 | 124.20 |
| C4 chat | 132 | 122.47 | 122.22 | 122.44 | 122.04 |
| All steps | 244 | 109.38 | 109.36 | 109.32 | 109.10 |

Both changes together saved a mean 0.276 ms and improved 134 of 244
steps in the second comparison. Resampling the matched sets 5,000 times
gave a 95% interval from a 0.02 ms slowdown to a 0.59 ms saving. Steps
within a request can be correlated, so this interval describes the
sample only. The evidence supports a reduction in kernel work. It does
not establish a consistent improvement in throughput.

### Integrated build at full capacity

We restored the 589,824-token pool and adaptive row pricing and ran the
same alternating C2 JSON and C4 chat probes, three of each per boot.
We compared the residual build with the integrated build in both boot
orders. All 18 replies in each boot matched. On the first integrated
boot we also checked one C1 chat, one C1 JSON and eight queued JSON
replies against the earlier traces. All ten matched. The queued probe
included two steps that mixed prefill and decode, so it cannot serve as
a timing comparison to the earlier decode-only trace.

The table gives the sum of engine decode times for the three repeats in
each boot. Each C2 pair generated 190 decode tokens, and each C4 group
generated 380. The change is the integrated build's time relative to the
residual build. Lower is faster.

| Probe | Boot order | Residual (ms) | Integrated (ms) | Change |
| --- | --- | ---: | ---: | ---: |
| C2 JSON | Residual first | 7,501.2 | 7,463.3 | −0.51% |
| C2 JSON | Integrated first | 7,490.4 | 7,541.7 | +0.69% |
| C4 chat | Residual first | 16,267.5 | 16,732.2 | +2.86% |
| C4 chat | Integrated first | 16,490.8 | 16,258.3 | −1.41% |

Across both orders the integrated build took 0.09% longer at C2 and
0.71% longer at C4. All 120 C2 steps matched in shape and progress.
For C4, both builds ran 279 steps in total. Only the last repeat in
each pair of boots matched step for step. Across these 98 matched C4
steps the median improved by 0.25 ms, but total time increased by
213.6 ms. In the first comparison 13 steps exceeded the control by
more than 10 ms, in three clusters totaling 345.4 ms of excess time.
The reverse comparison had three such steps. The original traces lack
per-rank kernel activity, so we reproduced the bursts with the probes
below. These short diagnostics use fixed prompts and admission timing.
They do not replace the deployment results.

### Proactive memory compaction

We repeated the three C2 JSON and C4 chat pairs and added five C4 groups
to observe more than a minute on each boot. We kept the full KV pool,
adaptive scheduler, 96-token cap and 32 ms admission gather. Each boot
produced the same 38 replies. We used two separate 10 ms checks.

* **Decode step.** Compare engine decode times at the same position in
  two runs. Keep a group only if the entire sequence matches in occupied
  slots, requests, verify rows, drafts, padding, committed tokens and
  generated tokens. Count a slowdown when the test exceeds the control
  by more than 10 ms.
* **Rank delay.** For each interval between two of the 275 graph
  collectives, subtract the median GPU time on the other three ranks
  from the local GPU time. Sum these signed differences within the step
  and flag a rank if the total exceeds 10 ms. This check works even
  when the scheduler makes different choices across boots.

The diagnostic binary buffered timestamps in memory and wrote them on
shutdown. On each host we traced entry and return of Linux
`compact_node` with the proactive flag and timed `kcompactd_do_work`
separately. We aligned kernel time to the local host timestamps of the
first and last collective posts in each step.

| Policy during requests | Decode steps | Steps with a rank delay | Largest delay | Overlap with proactive compaction on the delayed rank |
| --- | ---: | ---: | ---: | ---: |
| Original, 20 | 444 | 23 | 42.8 ms | 23 of 23 |
| Disabled, 0 | 445 | 0 | 6.4 ms | No proactive scans |

In the worst step, rank 1 spent 169.5 ms between collectives and 15.2 ms
in them. Its peers spent 127.0–128.1 ms between collectives and
56.7–57.8 ms in them. The peers waited for rank 1 throughout the pass.
The slowdown began in GPU work on the node scanning and moving pages in
shared memory. That node recorded zero direct compaction stalls. GPU
power and thermal slowdown counters stayed flat on all four ranks.

Changing only `vm.compaction_proactiveness` after warmup took the
daemon scan count across all nodes from 49,631,794 to 1,024 pages in
the request window. Allocation-driven compaction remained available.
All 60 C2 steps and 245 C4 steps matched across these two boots.
Zero were over 10 ms slower with proactive scans off. The worst
difference was +5.8 ms. Three C4 groups differed in scheduler decisions
and were excluded from the paired timing comparison.

#### Reversing the comparison on the regular binary

We ran the integrated binary with proactive compaction off first, then
restored 20 on all four nodes. We removed kernel tracing and used a
resident NVML monitor on both boots. In the earlier trace, smaller spikes
lined up with the monitoring process launching `nvidia-smi` every five
seconds. No subprocess was needed for GPU sampling in this comparison.

All 444 decode steps matched by position and workload. Each rate divides
the group's total generated decode tokens by its total engine decode
time. Each slowdown count uses the other boot as the reference.

| Workload | Steps | Decode tokens | Original, 20 (tok/s) | Disabled, 0 (tok/s) | Over 10 ms slower at 20 | Over 10 ms slower at 0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C2 JSON | 60 | 570 | 75.53 | 75.78 | 0 | 0 |
| C4 chat | 384 | 3,040 | 67.88 | 70.06 | 42 | 0 |

At C4, 42 steps accounted for 1,370.1 ms of the 1,392.1 ms difference
between boots. All 42 overlapped activity of at least one node's
`kcompactd0` in the 100 ms CPU samples. The host direct compaction
stall counters stayed flat and all serving processes held zero swap.
The largest slowdown with proactive scans off was 4.4 ms. In the original 49-step
comparison, the same 380 decode tokens took 6,076.1 ms with scans on
and 5,463.1 ms with them off.

#### Checking the policy from startup

We also set the policy to zero before loading weights and extended the
sequence by eight C4 groups. An hourly package check started on the head
node eight seconds into the first run. Two peers started their checks
11 and 20 seconds after the head. The head also ran DGX Dashboard
update queries. Its host counters recorded 385 direct compaction stalls
and 110,857 page migrations during the request window even though the
serving process held zero swap. The kernel can still compact memory
to satisfy allocations. The policy does not isolate a running model
from other users of memory bandwidth.

We repeated the 70 requests outside that maintenance window with the
same binary and settings. All replies matched. Of 836 steps during
maintenance and 837 on the repeat, 697 matched across complete groups.
We excluded three C4 groups with different schedules. In the matched
groups 48 steps were over 10 ms slower during maintenance and zero were
over 10 ms slower on the repeat. The repeat recorded zero page migrations
and zero direct compaction stalls on all four hosts during requests.
This comparison measures the combined interference during the maintenance
window. It cannot assign each delay to a particular service.

As a separate check against the earlier regular-binary run with scans
off, the same 697 steps had a maximum increase of 5.7 ms. We compared
the eight additional groups to the final group of that shorter run
after checking their schedules matched. We restored the original value
of 20 on all four hosts after testing.

The shorter, periodic slow reads in the standalone test below are a
separate observation.
For the opt-in host setting and rollback see
[memory on a serving node](../operations.md#memory-on-a-serving-node).

## Remaining headroom

### Verification with and without hindsight

The seven recorded proposals at every position reproduced the committed
token count of all 128 passes in the residual build's post-burst chat reply. For
each position and allowed depth (0, 2, 5 or 7), charge the pooled median
time of that shape and advance by the number of matching drafts, capped
at the chosen depth, plus one token. Stop at the reply limit. The
medians for 1, 3, 6 and 8 rows were 45.50, 63.30, 89.75 and 105.80 ms.

The actual sequence cost 8.045 s in this model. Working backward from
the end of the reply and choosing the cheapest remaining path at every
position took 108 passes and 6.668 s. This 17% gap requires knowing the
future and assumes fixed costs by shape. It is a bound in the replay
model only. Choosing depth two throughout cost 8.166 s. Choosing the
highest expected tokens per millisecond from the draft confidences alone
cost 8.098 s. Neither simpler policy beat the current schedule here.

We also checked whether the confidence head consistently mispriced a
prefix. At 18,675 positions with seven observable future tokens across
75 prompts it predicted 3.434 matching drafts per position and 3.459
matched. We held out one prompt class at a time, fitting a logistic
correction to the log odds of each prefix length on the other four.
We capped each longer prefix probability at the preceding one. The mean
squared probability error on held-out prompts rose from 0.10400 to
0.10431. Replaying each prompt alone from the same starting rate with
the median costs above, total modeled time rose from 436.29 to 438.31 s.
Only 19 of 75 prompts improved. We kept the existing confidence scores.

### Where long exchanges start

The detailed trace recorded each peer's arrival on each receiver. We
checked activation folds, up gathers and squared-norm gathers from graph
node 3 through 254 in the sequence of collectives, counting from zero.
This excludes the embedding and its immediate successors. In one pass
the communication thread paused for 28 ms between two detailed log
lines. The peers waited in the embedding and rank zero waited in the
next fold. Both calls include that same delay. The per-window logging
path is off in the standard deployment.

For each call taking at least 100 µs on any rank, check whether all
three receivers saw the same sender's first part finish at least 20 µs
behind the second-latest sender. Then check whether that sender spent
at least 20 µs longer than every other rank between the preceding call
ending and this one starting. Both comparisons use local time differences
and require no clock synchronization between nodes.

| Probe | Passes | Calls ≥100 µs | Both conditions met |
| --- | ---: | ---: | ---: |
| C1 chat, three rows | 41 | 338 | 308 |
| C2 JSON, 16 rows | 10 | 351 | 262 |
| C4 chat, four occupied slots | 43 | 975 | 786 |

In the last column the mean time per rank above the fastest rank's
collective duration summed to 0.62, 2.19 and 1.62 ms per pass respectively.
This measures how unevenly the ranks wait. A faster wire alone cannot
remove delays already present before the exchange. Adding all the peers'
waits would count the same delay several times.

Of the 308 C1 cases, 244 had the midpoint of the late rank's preceding
work in the same five milliseconds of a repeating 20 ms interval. To
check this independently, use the four node traces of C1 chat. Mark an
expert call slow when it takes over 10% longer than the median of the
other three builds at the same step and layer. Find the five-millisecond
window with the highest excess share of slow calls in the first 20
three-row passes of each trace. In the last 20 passes those windows
contained 43–61% of slow calls and 24–25% of all calls.

On an idle node, interleaving 24,000 launches each of a 64 MiB read,
the expert up and down kernels and a register arithmetic control showed
almost identical medians inside and outside the window. Rare slow calls
occurred in all four cases. The timing pattern is reproducible, but these
measurements do not identify a hardware cause.

### Separating launch gaps from memory stalls

We timestamped the start and end of every thread block on the device
and compared the span from first start to last finish with the interval
between surrounding timestamp kernels. In a random mix of 16,000 calls
of each kind, 390 reads of 64 MiB exceeded their median device span by
over 10%. No arithmetic call crossed that threshold. Including the
surrounding gaps gave 437 slow reads and 67 slow arithmetic calls.
The SM clock stayed close to 2.59 GHz during slow reads. A second run
with host scheduling, interrupt, workqueue and reclaim events recorded
539 slow reads out of 20,000 and again zero slow arithmetic kernels.
We did not find a recurring host event that explained the pattern.

In 16 paired blocks, each containing 1,024 reads and 1,024 arithmetic
calls per order, we compared strict alternation with a random shuffle.
We reversed the order of the two tests every pair. The same threshold
of 110% of the pooled read median gave 40 slow reads with alternation
and 365 with shuffling. Alternation had fewer in every pair. Mean read
time fell from 288.10 to 286.28 µs, a 0.63% difference. These synthetic
workloads isolate the effect of ordering. They give no estimate of a
gain from rescheduling dependent decode operations.

## Campaign comparison

The [four-node v2 deployment](../../deploy/cluster_ergo_exl3-3.08bpw-v2_w4.example.json)
served the same 225 requests on December 15, 17 and 18. All three runs
returned identical text, output lengths and finish reasons for each
request. The December 18 run used the integrated build and disabled
[proactive compaction](../configuration.md#linux-memory-compaction) on all
four hosts. The comparison includes both changes.

Each rate is the geometric mean of five class medians in engine decode
tokens/s. Each median uses three repetitions. Changes use the unrounded
rates. Positive values mean faster decode.

| Clients | Dec 15 | Dec 17 | Dec 18 | Change from Dec 15 | Change from Dec 17 |
| --- | ---: | ---: | ---: | ---: | ---: |
| C1 | 45.45 | 44.93 | 45.39 | −0.13% | +1.02% |
| C2 | 59.65 | 59.64 | 60.72 | +1.79% | +1.80% |
| C4 | 78.45 | 79.23 | 79.58 | +1.44% | +0.44% |
| C8 | 75.90 | 75.33 | 77.31 | +1.86% | +2.63% |

At C1, chat measured 31.80, 30.90 and 31.73 tokens/s respectively.
That puts December 18 **2.69% above December 17** and **0.21% below
December 15**. The first chat reply after the math burst took 138,
143 and 133 passes respectively.

The change from December 17 to December 18 varied by prompt class.

| Clients | Prose | Code | JSON | Math | Chat |
| --- | ---: | ---: | ---: | ---: | ---: |
| C1 | +0.16% | +1.00% | +1.08% | +0.17% | +2.69% |
| C2 | +0.83% | +2.47% | +2.55% | +2.36% | +0.81% |
| C4 | −0.19% | +0.19% | +0.91% | +0.28% | +0.99% |
| C8 | +2.67% | +1.79% | +3.19% | +4.03% | +1.48% |

C4 prose fell from 66.58 to 66.46 tokens/s. Both runs took 132,
139 and 140 steps across the three repetitions. Two repetitions were
faster and the middle repetition was slower. These small differences
describe the measured runs. Three samples per cell cannot establish
whether they persist across launches. See the [benchmark tables](../benchmarks.md)
for cold prefill, context scaling and the separate decode modes.

## Provenance

All runs used target snapshot `4e6532c07de6` and draft snapshot
`9fc9ead0bbf8`. The archived builds are the binaries used for the two
previous measurements. Patch hashes identify the tested source changes
relative to the indicated base, excluding this write-up.

| Build | Source revision and change | Serving binary SHA-256 |
| --- | --- | --- |
| Earlier archive | `27cf659b2d6f` plus `ec1caecd2d5f` | `1d77400e5c898fe0d9fc9395286885daa1a93e8b949552b795771c095494464e` |
| Later archive | `21bfd49b998c` | `cc85f2509d54765ecd12c58ef49f325f3f4467a8f2ed4bef1b1cc4043625d331` |
| December 18 campaign | `bf6d5b72cca5` | `eea4062f4bab53cf93d17523a79ab286a046ba9955e7e2381de212e5bb01ad76` |
| Proposal trace | `c767db8af199` plus instrumentation `b74bc9145a8c` | `f45592075e88a58f8ed6c747871d3efa92e9877ebafe63c26b2d3c0e4b915de5` |
| Scheduler | `c767db8af199` plus patch `a11fd5954f2c` | `aae00f0f9e0bda39038016aaf3f2cab849541367a9ae8a3896e34292ebc0f079` |
| Scheduler and residual kernels | `c767db8af199` plus patch `0e31f713115d` | `a98c7000ebb655c36e2c6577ca1702e21c55cb2b2fa561167b20f91f14d1f6a7` |
| With compact down rotation | `c767db8af199` plus patch `d59d12d5a571` | `8442fdefa6a60d02ccfe7088b87744453e6e96bade3546d8d45c5a3cb9557fd8` |
| Four paths, unused nodes disabled | `c767db8af199` plus instrumentation `01768f559439` | `6b380a045f62d68c9a4bfb6b31b8c2ac6d1abc1b2933f20f74250916bbd858fd` |
| Four paths, unused nodes removed | `c767db8af199` plus instrumentation `a30494d89ea8` | `68aa2cc7bcfd99fb095294da10e975cd2896e446f0c9f245903aaf4e16849c19` |
| Both activation changes | `c767db8af199` plus patch `f9c86a297993` | `7ab899f4870e669c4e2255003ae2ea461b251fac3d73d07ccbcb1abb97890f33` |
| Buffered collective timestamps | `c767db8af199` plus instrumentation `71c6139285d0` | `b5d8f3d055b035867f1479f117baa65503d0ceb0dc385ee017e3857d52ff9bc2` |
