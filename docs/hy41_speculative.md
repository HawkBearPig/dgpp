# Hy4.1 Flash verification on four GB10 GPUs

Use the [TP4 deployment](../deploy/cluster_hy4.1-flash_bf16_w4.example.json)
unchanged, including depth-three DFly and per-request adaptive scheduling.
One active client can run a graph with one to four target rows. Count
committed decode tokens, including the effect of truncating the last step
to the remaining request budget. Check attempts and accepts separately at
each depth. This document records development controls. See the
[transport comparison](#final-comparison-with-adaptive-speculation) for
the measured gap to continuous reads and the
[scalar verification results](#release-controls-with-adaptive-speculation)
for changes in work per committed token. On a 100-token code reply
the [complete request](#read-volume-over-the-complete-reply) needed
about 1.8% fewer L2 read misses per decode token with the new
policy. Dividing the measured volume by unsampled time gives
193.0–193.4 GB/s per GPU. The subsequent
[register implementation](#verify-the-release-dispatch)
measured 194.2–194.9 GB/s on the same basis. The
[concurrent reader experiment](#how-much-more-traffic-fits-during-speculative-decoding)
reached 229.67–229.73 GB/s of sampled L2 read misses per GPU
including synthetic reads. The extra work slowed decoding. Useful
model traffic still falls short of the 234 GB/s read control.
The [complete position trace](#measure-proposals-at-skipped-positions)
tests how verification changes the next opportunity to draft.
The [overlap controls](#why-full-weight-staging-lost)
separate how much useful work the GPU can start early from how
much the implementation costs. The [whole-step execution study](hy41_execution.md)
combines recorded matrix addresses with real four-rank transfers
and checks the resulting schedules in live speculative inference.
The [expert scheduling study](hy41_critical.md) follows that baseline
through per-expert readiness, forced delays and a two-launch pipeline.
The [native comparison](hy41_critical.md#verify-the-native-schedule)
saved 0.286 ms per speculative step in eight paired trials. Its
two calibrated traces estimated 195.1–195.4 GB/s per GPU.

### Running the experiments after a scheduling change

Several historical controls here use 40 engine steps for 99
decode tokens. Measure the cold single-client code request on
the matching release first. Use 100 output tokens, the same
prompt and two cold repetitions. Verify that both step counts
agree. The scalar scheduler with shard scores used 43 steps.
Set the following variable before starting the corresponding
diagnostic world. The default of 40 reproduces the earlier
experiments. The reports read the length from the engine log.

```bash
export DGPP_HY41_BURST_STEPS=43
```

For the suffix experiment set `DGPP_HY41_SUFFIX_REPLAY` to the
same number. For counter sampling set `DGPP_HY41_TRACE_STEPS`
to that number too. Leave the latter unset for ordinary timing.
If the cursor paths or step counts differ between measured
requests, discard the comparison. Rerun the matched controls
when the policy changes. The earlier bandwidth estimates apply
to their own schedules.

## Locate overlap inside the attention block

The [interval analysis](hy41_projection.md#measure-read-misses-in-each-speculative-interval)
placed 30% of the estimated difference from continuous reads in attention
and its input projections. To see which inputs reached the GPU late, trace
individual graph nodes while the actual four-rank exchange is running.

Build the [CUPTI diagnostic](../tools/hy41/kernel_timeline.cuh) with a
CUDA 13 toolkit that provides `CUDA::cupti`. It subscribes to the graph
node clone callback to relate the nodes in an instantiated executable
to their original dependencies. It also collects concurrent kernel
activity. Run this tool separately from PM sampling. The release server
and the regular speculative trace do not subscribe to these callbacks.

Use the [cluster setup](hy41_projection.md#replaying-a-live-tp4-step)
and point `release` at a release control directory containing the
matching cold `free1.json`. Set `log` to a fresh directory. Keep swap
at zero on the tested executable and check all four binary hashes,
the cold token counts and the four operation streams on each boot.

```bash
cmake --build build-hy-release --target hy41_spec_timeline hy41_spec_replay -j6
export DGPP_HTTP_BIND=127.0.0.1 DGPP_HTTP_PORT=18741 DGPP_NO_SWAP=1
function hy41_code_burst() {
    python3 scripts/timed_load.py 127.0.0.1 18741 --classes code --warm 0 \
        --repeat "$1" --concurrency "$2" --max-tokens "$3" --json-out "$log/$4.json"
}
args=(--config deploy/cluster_hy4.1-flash_bf16_w4.example.json
      --bin "$PWD/build-hy-release/hy41_spec_timeline" --log-dir "$log")
scripts/dgpp-cluster up "${args[@]}"
hy41_code_burst 1 1 100 condition
hy41_code_burst 1 1 100 free1
scripts/dgpp-cluster down "${args[@]}"
python3 tools/hy41/spec_report.py "$log" --reference "$release" --files condition.json free1.json
python3 tools/hy41/kernel_report.py "$log" "$release/free1.json"
```

The [report](../tools/hy41/kernel_report.py) checks the entire kernel
set for every graph launch. It walks the input and output dependencies
of each of the 42 attention blocks, drops the conditioning burst and
summarizes the remaining launches by target width. A negative lead
means the reader finished after its consumer started. Either kernel
can be working on other tiles in that interval. A start time includes
any subsequent wait inside the kernel. Overlapping times cannot be
summed to get step time.

On four-row sliding attention the initial timeline showed 125.2 µs
of output-weight reads starting 62.9 µs before the output product.
On average they overlapped the product by 62.3 µs. The gate finished
47.2 µs before the value product started. The counterfactual to test
was moving the reads closer to the start of the layer. Activity tracing
itself added about 0.9 ms before the first exchange. Use uninstrumented
release runs for throughput and compare alternative schedules with
the lighter GPU timestamps.

## Isolate the KV and output reads

Start another boot. Use a fresh `log` directory. The experiment
retains verification, the 239 transfers, all output products and the
subsequent draft. It changes only the two schedules below on scalar
steps with two to four target rows.

* Read the BF16 KV-B matrix on a separate branch after the low
  projection gather, while unpacking, normalization and the high
  query run. Finish the branch before the output projection. The
  absorption and value kernels can consume data before the read
  finishes because the weights are immutable.
* Start the existing 8 MiB output-weight window after the low-rank
  normalization. The original start followed rotation and group
  selection. The output product retains its dependency on the gated
  values.

```bash
args=(--config deploy/cluster_hy4.1-flash_bf16_w4.example.json
      --bin "$PWD/build-hy-release/hy41_spec_replay" --log-dir "$log")
DGPP_HY41_REPLAY_ATTENTION=1 scripts/dgpp-cluster up "${args[@]}"
hy41_code_burst 28 1 100 repeated1
hy41_code_burst 1 1 100 free1
hy41_code_burst 1 8 48 free8
scripts/dgpp-cluster down "${args[@]}"
python3 tools/hy41/spec_report.py "$log" --reference "$release" --replay \
    --files repeated1.json free1.json free8.json
```

The [four schedules](../tools/hy41/attention_branches.cuh) use the
same deterministic choice on all ranks. Arm zero is the shipped graph.
The other graphs restore the later output read, remove the KV-B read
or do both. The report verifies which experiment each rank ran.
Leaving `DGPP_HY41_REPLAY_ATTENTION` unset selects the earlier
[query and router comparison](hy41_projection.md#isolate-the-reads-at-the-depths-in-use).

In each experiment, match the prompt, initial position, number of
target rows and final position. Average repeated observations in each
arm at a position, then weight each matched position equally. The
first build inserted the two changes into the control. The second
removed them from the new capture, reversing the assignment of
the treatments to launch indices. Both measured 1,185 steps per
rank, including 1,160 steps in 29 single-client requests. The
eight-client burst checks responses and rank agreement.

| Target rows | Matched positions | Earlier output alone, ms saved | KV-B alone, ms saved | Both, ms saved | Both faster |
|---|---:|---:|---:|---:|---:|
| 2 | 3 | 0.263 / 0.341 | 0.637 / 0.579 | 0.751 / 0.784 | 3 / 3 on each run |
| 3 | 9 | 0.248 / 0.231 | 0.655 / 0.623 | 0.728 / 0.658 | 9 / 9 on each run |
| 4 | 28 | 0.249 / 0.273 | 0.558 / 0.607 | 0.673 / 0.684 | 28 / 28 on each run |

In the first comparison 0.704 ms of the 0.691 ms mean improvement
was in the attention intervals including the projections and transfers.
The other intervals together cost 0.013 ms. A second timeline showed
the sliding value product falling from 28.50 to 11.67 µs and the
output product from 72.05 to 65.27 µs. The high query lengthened
from 28.90 to 35.03 µs. The KV-B reader was still active for 36.13 µs
after absorption began.

This suggested a test with identical byte count. Each sliding head
contains 192 key rows followed by 256 value rows, all 512 channels
wide. Read the key rows of **all** heads before their value rows.
This saved 0.103 ms across the complete graph and won at 36 of
40 matched positions. The indexed interval changed by less than
0.001 ms on average. Keep the reordered read on sliding layers.
Reordering the output weights by 1,024-channel K slices cost
0.103 ms. Keep the original contiguous output reads.

A final reversal after the read-order change used manifest prefix
`dc6a6a6fd83972fa` and binary prefix `e3f00b9d2392dcb2`. Compared
with both reads disabled or delayed, keeping the two schedules saved
0.821, 0.714 and 0.754 ms at two, three and four rows respectively.
The combined change won at all 40 matched positions.

## Route the verification rows together

The [router](../src/kernels/moe.cu) used a sixteen-row grid on
two to four rows. It launched 1,024 blocks per routed layer. At most
256 blocks used their output. Assign one expert to each warp and
share its gate across all four rows. Four warps per block now cover
512 experts in 128 blocks. The last group masks the unused outputs.
There are twelve vectors per lane for a 3,072-wide input. Unrolling
the loop lets the GPU issue their loads together. The FMA and
shuffle order stays the same. Preserve the prior shapes for one
row and for five or more rows.

In a four-way replay the new grid with early reads saved 0.147 ms
per step. A second experiment reversed the treatment order and
tested the load timing. At 40 matched positions, mean savings were
0.117 ms for early reads, 0.144 ms for unrolled loads after the
wait and 0.104 ms for looped loads after the wait. The unrolled
version after the wait won at 39 positions. Its feed-forward
intervals accounted for 0.139 ms of the improvement. Use that
version. The [router tests](../tests/cuda/glm_moe_test.cu) include
both edges of this dispatch range.

## Shorten the sequential part of DFly

Each corrected draft token depends on the preceding winner. The
hidden part of the gate and up products for all three proposals
is already available before the first winner. For one or two
requests all these rows fit in a single MMA tile. At the first
slot, [DFly](../src/models/hy41/dfly.cu) normalizes all the hidden
rows and reads their shared weights once. After 3,072 input
channels, save the FP32 accumulators for the two later slots in
the previous fusion buffer. As each embedding becomes available,
resume the same chain of MMA instructions. Rounding to BF16 here
or combining two independently reduced dot products can change
the next winner. This removes 14.16 MB of repeated packed weight
loads per GPU per step before accounting for cache hits.

The 128 by 3,072 down projection uses only four packed thread
blocks. During the first correction gather, expand it once into
786,432 bytes of retired attention scratch. The three slots share
the result. Leave split-K disabled to preserve the order of
accumulation. Both changes reuse existing allocations. The
[CUDA test](../tests/cuda/hy41_dfly_test.cpp) checks the bits of
the intermediate activations and outputs after graph capture and
replay, including escape columns, raw rows and padded inputs.

For each comparison, the GPU timestamps cover 1,160 steps in 29
requests per build, matched by start, target width and end position.
The 41 groups include two widths at cursor 100. Times
are means across groups in µs. The last column spans the end of
exchange 232 in the fifth draft block through publication.
The two tests used different target
replay schedules. Use the corresponding pair for each local change.

| Change | Affected interval | Before | After | Through publication, before → after |
|---|---|---:|---:|---:|
| Carry the gate and up accumulators | Prepare slots two and three | 108.75 | 63.77 | 988.51 → 941.96 |
| Share the expanded down weights | Apply three corrections | 159.69 | 135.73 | 939.72 → 920.62 |

The sum of the correction gathers rose from 33.96 to 37.66 µs with
expansion. The complete draft interval fell from 2,912.45 to
2,881.17 µs in the first test and from 2,880.76 to 2,853.01 µs
in the second. Both intervals through publication improved in
all 41 groups. Measure the combined effect separately with the
release binary.

## Compare complete runs

Use [the cold controls](hy41_flash_plan.md#measure-the-speculative-deployment)
with the release server. On each boot run four pairs of code bursts
in one-client then eight-client order. Use the same token budgets
as for the replay above. Next run the 32-token chat, code and math
mix twice at one, four and eight clients. Keep the warm-up out of
the measured phases. Compare the prompts, responses, generated IDs
and counts of attempts and accepts. The denominator for each decode
rate is the sum of engine step time across the corresponding bursts.

Run control, combined, combined, control. The second control boot
was unusually slow across all five workloads. Repeat that pair
in combined, control order. Keep all three pairs. Within each boot
combine the committed tokens and engine step times for the same
workload and concurrency. Use the median of the three boot rates
to limit sensitivity to the slow boot. The pooled comparison
counts all bursts equally by summing tokens and times over all
three boots. Cold prefill is the median in seconds across the
individual measured bursts.

| Workload | Clients | Control decode tok/s by boot | Combined decode tok/s by boot | Median change | Pooled decode tok/s, control → combined | Cold prefill s, control → combined |
|---|---:|---|---|---:|---:|---:|
| Code | 1 | 62.64, 59.15, 62.75 | 64.40, 64.36, 64.44 | +2.80% | 61.47 → 64.40 | 0.2010 → 0.2009 |
| Code | 8 | 162.65, 156.52, 162.87 | 163.42, 163.25, 163.71 | +0.47% | 160.63 → 163.46 | 0.3864 → 0.3844 |
| Mixed | 1 | 64.01, 62.51, 64.11 | 65.86, 65.76, 65.70 | +2.73% | 63.54 → 65.78 | 0.1987 → 0.1991 |
| Mixed | 4 | 120.95, 118.41, 120.98 | 121.43, 121.17, 121.14 | +0.18% | 120.10 → 121.25 | 0.2848 → 0.2834 |
| Mixed | 8 | 179.97, 173.22, 180.27 | 180.79, 180.75, 180.54 | +0.43% | 177.76 → 180.69 | 0.3439 → 0.3433 |

On one client, each build committed 1,188 code tokens in 480
steps with 480, 432 and 330 attempts and 348, 240 and 132
accepts. The mixed probes committed 558 tokens in 216 steps
with 216, 210 and 195 attempts and 168, 96 and 78 accepts.
The single-client decisions agreed per burst at every depth.
The median code step fell from 39.51 to 38.43 ms across boots.
Pooling the slow control with the other two increases the code
gain to 4.77%. Its cause is unresolved. At eight clients a few
proposals differed. The small changes at four and eight clients
need more repetitions to resolve.

The six boots matched 357 comparable sequences covering 13,599
token IDs, including the separate text and image controls on the
first pair. All four ranks ran the expected binary with zero
process swap and identical operation streams within each boot.
Cold probes reported zero cache hits. Separate long code probes
matched the reference responses. The single 23,645-token request
used 9.430 s of prefill and delivered 66.66 decode tokens/s.
Eight simultaneous requests totaling 19,064 input tokens used
7.104 s of prefill and delivered 238.87 decode tokens/s.

These experiments used base `a629f38ec83f09f49ba81f27b8e03bfd8fb46b9e`
with local changes. The table gives SHA-256 prefixes for the
source manifest and executable. Each diagnostic has a separate
executable. The initial throughput comparison uses only the two releases.

| Build | Source manifest | Executable |
|---|---|---|
| Release control | `3887a1ffe3c0a3db` | `5863333ae253b607` |
| First attention timeline | `f5fb4b5fd3e701d7` | `b4822835301fbf05` |
| Insert both attention branches | `862ac47937777d0f` | `d4ed4cad62507708` |
| Remove both branches, continue draft products | `98c2c8045afdfe26` | `6b96a2283ffddaac` |
| First router comparison | `8354dadf7e6865fd` | `aecf7d440c45b931` |
| Second attention timeline | `402d8aefc7b67345` | `b04230d7a82ee965` |
| Second router comparison, share down weights | `625e0c2ff0606724` | `702717eb2669772f` |
| Read order | `d07df62252db240e` | `cf972a2818cf5141` |
| Combined release | `a7736552503d368a` | `84ce00ad868dea9e` |
| Control with counter calibration | `1e7fac8afd3c5b77` | `700976ea913518b5` |
| Combined with counter calibration | `bfb390cf6d1b5510` | `e27100583724d22a` |

## Check that the improvement survives the entire step

Repeat [the calibrated single-client probe](hy41_projection.md#measure-read-misses-in-each-speculative-interval)
at 10 and 20 µs sampling. Keep the diagnostic executable and
collector fixed across periods. Set `baseline` to the corresponding
control trace directory and pass the new capture's four raw files
in rank order.

```bash
python3 tools/hy41/spec_counters.py "$log" "$release/free1.json" \
    "$work"/rank{0,1,2,3}.raw --stream-gbps 234 --baseline "$baseline"
```

The optional baseline comparison requires the same prompt, response,
cursor transitions, verification widths and 239 message sizes
at every step. For each position, subtract durations measured
locally before averaging the four ranks. Include the interval to
the next graph entry. Both comparisons matched 40 steps, with
40, 37, 28 attempts and 29, 20, 11 accepts. All 37 complete
interior intervals improved in each comparison.

| Per GPU, per step | Control 10 µs | Combined 10 µs | Control 20 µs | Combined 20 µs |
|---|---:|---:|---:|---:|
| Time without sampling, ms | 39.823 | 38.856 | 39.745 | 38.804 |
| Time with sampling, ms | 42.562 | 41.668 | 42.854 | 41.825 |
| Sampled L2 read misses, GB | 7.5384 | 7.5506 | 7.5711 | 7.5764 |
| Rate during sampling, GB/s | 177.12 | 181.21 | 176.67 | 181.15 |
| Estimated rate without sampling, GB/s | 189.3 | 194.3 | 190.5 | 195.2 |
| Difference from streaming, ms | 7.608 | 6.588 | 7.390 | 6.426 |

The estimated rates assume identical miss volume with and without
the sampler. Read misses exclude writes and other memory traffic.
The new estimates reach 83.0–83.4% of the 234 GB/s read control.
An earlier 10 µs capture failed the continuity check on one rank
with a 5.047 µs gap. Repeat the entire capture if this happens.
The replacement used the same binary, with diagnostic source manifest
`be80050654b65464` after adding the wait experiment.

| Interval | ms saved at 10 / 20 µs | Remaining difference from streaming, ms at 10 / 20 µs |
|---|---:|---:|
| Attention after the low gather | 0.790 / 0.730 | 0.904 / 0.849 |
| Work leading to the low gather | 0.001 / 0.000 | 0.522 / 0.555 |
| Feed-forward input | 0.135 / 0.142 | 0.709 / 0.765 |
| Routed experts | −0.043 / −0.044 | 1.374 / 1.350 |
| Feed-forward output | −0.002 / 0.001 | 0.568 / 0.521 |
| Target exchanges | 0.004 / 0.058 | 1.307 / 1.188 |
| Draft through publication | 0.081 / 0.072 | 0.834 / 0.825 |
| Entire step including other intervals | 0.968 / 0.941 | 6.588 / 6.426 |

For each interval the last column subtracts the sampled miss volume
divided by the streaming rate from the new unprofiled time. It
locates intervals with lower traffic. A consumer can be working
from cache while another branch issues the reads. In particular,
the time occupied by a transfer includes any useful overlapping
work. A separate intervention is needed to estimate its cost.

## Which distributed dependencies delay a speculative step?

Use a private diagnostic world with the same deployment. The
[wait replay](../tools/hy41/layer_replay.cu) requires exactly the
following sequence. It cannot serve arbitrary prompts. Use a fresh
log directory and the same code burst function as above.

```bash
cmake --build build-hy-release --target hy41_spec_wait -j6
args=(--config deploy/cluster_hy4.1-flash_bf16_w4.example.json
      --bin "$PWD/build-hy-release/hy41_spec_wait" --log-dir "$log")
scripts/dgpp-cluster up "${args[@]}"
hy41_code_burst 32 1 100 repeated1
scripts/dgpp-cluster down "${args[@]}"
python3 tools/hy41/spec_wait.py "$log" "$release/free1.json"
```

First condition the adaptive scheduler. Then record the local
contributions and delivered results at each of the 216 target
exchanges for all 40 steps. Index the recording by step within
the request. At a replayed position the target width must match
before reading the saved data. Check both ends of each cursor
transition and reconcile them with the engine's proposal and
acceptance counts at all three depths.

Repeat fifteen schedules twice using the
[rotating and reversed order](hy41_projection.md#measure-the-cost-of-waiting-for-each-group-of-exchanges).
Run all target products, all exchanges and the actual verifier
and draft. The original graph performs no substitution. In the
other graphs, compare each local contribution to the recording,
transmit the live contribution and check the actual delivery in
a separate buffer. Restore the recorded result to the model.
The locked graph waits for each delivery before the next consumer
can use that result. In the fully released graph all consumers
can proceed immediately after the restore. The verifier still
waits for the last transfer. The other schedules release only one
group or retain only one group. The effects can interact.

On the combined build the diagnostic used manifest and binary
prefixes `dc6a6a6fd83972fa` and `8fd83c7d61cd9b12`. All 32 cold
replies and 967,680 checked deliveries matched. Use the first
30 interior positions for timing to keep two complete cycles of
the preceding schedule. Average the observations on all four
ranks and both sweeps at each position.

| Dependency group | Count | Mean ms saved first | First wins / 30 | Mean ms saved last | Last wins / 30 |
|---|---:|---:|---:|---:|---:|
| Low projection gather | 42 | 0.178 | 27 | −0.004 | 19 |
| Attention output reduction | 42 | 0.489 | 29 | 0.570 | 28 |
| Feed-forward input gather | 41 | 0.176 | 27 | 0.189 | 24 |
| Routed latent reduction | 41 | 0.335 | 27 | 0.417 | 27 |
| Feed-forward output gather | 41 | 0.133 | 23 | −0.031 | 21 |
| Remaining target messages | 9 | 0.141 | 26 | 0.094 | 25 |

The locked and fully released graphs averaged 39.728 and 38.376 ms.
The paired difference was 1.351 ms and the release won at every
position. The unmodified graph in the same experiment averaged
38.933 ms, 0.557 ms slower than the fully released graph. The
extra checks, copies and dependencies change the schedule. The
1.351 ms measures the effect of the consumer waits with those
checks present. It cannot be subtracted from a serving measurement.

Releasing just the attention output reductions saved 0.506 and
0.472 ms in the two orders. Releasing the routed latent reductions
saved 0.343 and 0.328 ms. The two groups lead in both contexts.
The low projection gather was more expensive on the earlier
one-row graph. Prioritize the reductions when testing real work
that can proceed before all four contributions arrive.

### Move the shared product before the latent result arrives

Use the same timeline as for the attention analysis. Add
`--reductions` to the kernel report to follow the two chains
feeding the 41 routed layers. Measure all starts relative to the
end of the product or accumulation that supplied the reduction.
The following observations come from 4,592 four-row instances
of each reduction across four GPUs, with binary prefix
`7ae12162d2514bf5` and manifest `dc6a6a6fd83972fa`.

| Reduction | End of reduction, µs | Reader starts, µs | Last reader finished, µs | Consumer started, µs |
|---|---:|---|---:|---:|
| Attention output | 31.82 | 0.68, 21.10, 39.74 | 47.71 | 32.50 |
| Routed latent | 27.01 | 0.51, 23.02 | 30.49 | 4.98 |

The paired output kernel starts during the latent reduction and
waits for the latent activation before computing either product.
The shared expert activation already exists. Test splitting the
two products, replacing the second weight reader with the actual
shared projection. Save its rounded BF16 result in the existing
shared scratch. The latent projection reads that result before
adding the two rounded products. Keep the same MMA order.

On manifest `347c2427fe3be222`, binary `700486273a42ab42`, the
following changes are ms saved on the live speculative graph
at 40 matched positions.

| Start shared product | Expert interval | Latent reduction | Following output | Whole graph | Wins |
|---|---:|---:|---:|---:|---:|
| At the reduction | 0.007 | −0.007 | 0.020 | −0.026 | 16 |
| After the latent weight read | 0.009 | 0.137 | −0.433 | −0.376 | 0 |
| Before expert accumulation | −0.110 | −0.004 | 0.103 | −0.034 | 14 |

In the earliest schedule the preceding expert work took more time
than the output saved. Retain the paired product in the release.

### Feed the three input products together

At the attention reduction the third weight reader started 7.24 µs
after the consumer kernel began. The input kernel assigns the latent
projection, gate and up products to three warps in each block. Each
reads a separate packed matrix of 384 by 3,072 weights on its owner.
Each matrix spans 27 stripes of 64 KiB. The existing 4 MiB window
reads 27 stripes of the first matrix, then 27 of the second and
the first ten of the third.

Replace the three readers with one kernel on the same stream and
use the same four-rank, four-way comparison at matching positions.
Each arm keeps all 239 exchanges, the real input projections and
the draft. In the second experiment exchange the launch indices
assigned to the original graph and the best schedule from the first.

| Reader | Stripes | Loads in flight per thread | Mean ms saved | Faster positions |
|---|---|---:|---:|---:|
| One kernel, original order | 27, 27, 10 | 2 | −0.015 | 17 / 40 |
| Ten triples then seventeen pairs | 27, 27, 10 | 2 | 0.081 | 32 / 40 |
| Triples then one extra latent stripe | 22, 21, 21 | 2 | 0.060 | 31 / 40 |
| All three matrices, second run | 27, 27, 27 | 3 | 0.015 | 24 / 40 |
| Ten triples then seventeen pairs, second run | 27, 27, 10 | 2 | 0.085 | 34 / 40 |
| Same stripes, issuing all three together | 27, 27, 10 | Up to 3 | 0.003 | 21 / 40 |

The first comparison used manifest and binary prefixes
`e808d36b17864d02` and `0892813e06bed1a1`. The second used
`02b98c681aa200ae` and `4beec2903d48e2c2`. At four rows the
interleaved two-load kernel saved 0.090 and 0.093 ms. At three it
saved 0.107 and 0.049 ms. At two it cost 0.081 ms in one run
and saved 0.121 ms in the other. Restrict the change to three
and four rows with the light load schedule. Preserve the input
addresses, byte budget and stream dependencies. This removes
82 kernel launches from each eligible step.

## Release with interleaved reads

Compare three fresh boots of the interleaved release against the same
three control boots as in the [initial comparison](#compare-complete-runs).
All runs use the unchanged TP4 deployment and adaptive DFly.
The interleaved release used source manifest `4ed6023da8c49881` and
binary `c9aa7083e9fe4715` on the same base revision. The first
two decode columns give the median of the three rates on each
build. Cold prefill uses the median across individual bursts.

| Workload | Clients | Control decode tok/s | Interleaved decode tok/s | Change | Pooled decode tok/s, control → interleaved | Cold prefill s, control → interleaved |
|---|---:|---:|---:|---:|---:|---:|
| Code | 1 | 62.64 | 64.42 | +2.84% | 61.47 → 64.39 | 0.2010 → 0.2010 |
| Mixed | 1 | 64.01 | 65.90 | +2.94% | 63.54 → 65.90 | 0.1987 → 0.1995 |
| Mixed | 4 | 120.95 | 121.25 | +0.25% | 120.10 → 121.21 | 0.2848 → 0.2855 |
| Mixed | 8 | 179.97 | 180.49 | +0.29% | 177.76 → 180.39 | 0.3439 → 0.3457 |
| Code | 8 | 162.65 | 163.33 | +0.42% | 160.63 → 163.24 | 0.3864 → 0.3876 |

The single-client code rates were 64.44, 64.42 and 64.32.
The median boot took 38.42 ms per step, down from 39.51 ms.
The slow control boot increases the pooled gain to 4.76%.
Mixed rates were 65.99, 65.90 and 65.80. Attempts and accepts
matched at every depth in every one-client burst. At eight clients,
some proposals differed. The small changes at higher concurrency
remain uncertain.

Each boot passed the four-rank binary, swap, cold cache and operation
stream checks. The three pairs matched all 357 deterministic
sequences and 13,599 generated IDs. The separate long code probes
matched the reference. The 23,645-token input took 9.463 s to
prefill and decoded at 66.70 tok/s. The eight simultaneous inputs
totaling 19,064 tokens took 7.125 s to prefill and decoded at
238.43 tok/s.

To isolate the last change, run separate readers then interleaved
readers, then reverse the order on two more boots. At one client,
code went from 64.44 to 64.44 and from 64.23 to 64.42 tok/s.
Mixed prompts went from 65.70 to 65.99 and from 65.51 to 65.90.
The individual effect on code is small beside the improvement
from the attention schedule.

### Check the mechanism on the interleaved build

The timeline with source manifest `2390a0dbfe84b52c` and binary
`e085a2793ec95e83` matched the release responses. In the 4,592
four-row attention output reductions feeding routed layers, the
single reader started 0.53 µs after the producer finished. It
finished at 42.01 µs, 9.35 µs after the consumer began. The
corresponding interval with three readers was 15.21 µs. The
eligible release graphs went from 1,879 to 1,797 kernels.

Repeat the two calibrated probes with source manifest
`fa8ba453e043bd0f` and executable `8ff3c5a3d1317900`. Both
matched the control at all 40 positions. All 37 interior
start-to-start intervals improved at both periods.

| Per GPU, per step | Control 10 µs | Interleaved 10 µs | Control 20 µs | Interleaved 20 µs |
|---|---:|---:|---:|---:|
| Time without sampling, ms | 39.823 | 38.739 | 39.745 | 38.749 |
| Time with sampling, ms | 42.562 | 41.485 | 42.854 | 41.667 |
| Sampled L2 read misses, GB | 7.5384 | 7.5491 | 7.5711 | 7.5745 |
| Rate during sampling, GB/s | 177.12 | 181.97 | 176.67 | 181.79 |
| Estimated rate without sampling, GB/s | 189.3 | 194.9 | 190.5 | 195.5 |
| Difference from streaming, ms | 7.608 | 6.478 | 7.390 | 6.380 |

The estimate reaches **83.3–83.5%** of the measured 234 GB/s read
stream. It assumes the same read misses without the observer. This
hardware did not expose the direct DRAM byte count. Sampling alone
increased target exchange intervals by 2.21–2.26 ms per step.
Use the unprofiled intervals to attribute changes in execution time.

| Interval | ms saved at 10 / 20 µs | Remaining difference from streaming, ms at 10 / 20 µs |
|---|---:|---:|
| Attention after the low gather | 0.801 / 0.719 | 0.926 / 0.805 |
| Work leading to the low gather | 0.000 / 0.000 | 0.520 / 0.573 |
| Feed-forward input | 0.172 / 0.179 | 0.677 / 0.733 |
| Routed experts | −0.054 / −0.067 | 1.373 / 1.360 |
| Feed-forward output | −0.004 / −0.002 | 0.566 / 0.515 |
| Target exchanges | 0.065 / 0.112 | 1.231 / 1.197 |
| Draft through publication | 0.102 / 0.069 | 0.815 / 0.827 |
| Entire step including other intervals | 1.085 / 0.996 | 6.478 / 6.380 |

Attention and the feed-forward input improved at all 37 positions
in both comparisons. The expert interval lengthened at 32 and 31
positions. A faster step can still expose more work in another
interval. Each row includes work on overlapping branches.

## Follow the reductions from staging to completion

Use the same two single-client bursts as for the timeline. The
[transport diagnostic](../tools/hy41/spec_transport.py) combines
the graph timestamps and [per-peer bus observations](hy41_projection.md#locate-waits-on-the-four-ranks)
on the running model. Run without counter sampling. Use the same
environment and burst function as above and a fresh log directory.

```bash
cmake --build build-hy-release --target hy41_spec_transport -j6
args=(--config deploy/cluster_hy4.1-flash_bf16_w4.example.json
      --bin "$PWD/build-hy-release/hy41_spec_transport" --log-dir "$log")
scripts/dgpp-cluster up "${args[@]}"
hy41_code_burst 1 1 100 condition
hy41_code_burst 1 1 100 free1
scripts/dgpp-cluster down "${args[@]}"
python3 tools/hy41/spec_transport.py "$log" --reference "$release"
```

Check the size, direction and both GPU timestamps for every exchange
against its graph node. The first run matched 19,120 exchanges per GPU
on source manifest `c5590951b9d917b0`, binary `37e8de442789ec51`.
The maximum local clock calibration half-width was 544 ns. Exclude
the conditioning request and the first and last measured steps. The
38 interior steps contain 1,596 attention reductions and 1,558
latent reductions per GPU. The clock handshakes themselves can
change the time of entry to a graph. Keep the first gather separate.

For each pair of ranks, subtract the local send timestamp from
the local receipt timestamp for that peer. Average over both
directions. This cancels the clock origins. The result includes
the time before the receiving GPU observes and checks the last
chunk. The six pair means ranged from 10.76 to 11.85 µs on attention
and from 11.86 to 12.14 µs on latent reductions. The small spread
between pairs limits the case for optimizing a particular link.

| Mean µs per exchange | Attention output | Routed latent |
|---|---:|---:|
| GPU start through last block staged | 2.145 | 2.246 |
| Stage to host ready | 3.207 | 3.324 |
| Ready to mean post completion | 1.052 | 0.950 |
| Mean post completion to mean peer observation | 11.306 | 11.992 |
| Mean to last peer observation | 3.593 | 3.288 |
| Last observation to completion | 0.642 | 0.638 |
| Total | 21.946 | 22.438 |

### Stop reading full chunks while the weight reader is active

The [write transport](../src/net/bus_kernel.cu) used a warp per
512-byte chunk. Waiting for a peer repeatedly loaded the entire
chunk and checked its contents. In the new kernel, three lanes
each poll one generation word, one per peer. When all three are
present the warp reads the full chunks. It still checks the
generation, index and payload of every copy and retries any torn
read. The grid, staging, transfer bytes, rank order of additions
and graph edges stay unchanged. The [test](../tests/cuda/bus_test.cu)
covers missing generations, a corrupt payload with a current
generation and a complete in-place sum at all four sizes.

In two four-way comparisons, change only the kernel functions on
the same 42 attention and 41 latent reductions. Keep all 239
messages, projection and expert work, verification and drafting.
Each experiment measured 1,160 scalar steps in 29 requests followed
by an eight-client check. Compare 40 positions with matching cursors
and row counts and all four arms present. Exchange the assignments
of the original kernel and the combined change on the second run.

| Change | Mean ms saved | Median ms saved | Wins / 40 |
|---|---:|---:|---:|
| Specialize for four ranks only | −0.003 | −0.011 | 18 |
| Check generations, poll continuously | 0.223 | 0.234 | 36 |
| Check generations, retain the 400 ns sleep | 0.245 | 0.249 | 39 |
| Attention only, second run | 0.109 | 0.137 | 30 |
| Latent only, second run | 0.112 | 0.118 | 31 |
| Both with sleep, second run | 0.225 | 0.234 | 38 |

The first source and binary prefixes were `7a4096c6a752ac0b` and
`1b57fcf157e27a09`. The second were `83c25af8ea005202` and
`21c6211a2f0099f8`. In the second run the attention reductions
themselves cost an extra 0.041 ms. Including the following input
and gather turned this into a 0.105 ms saving. Latent reductions
saved 0.056 ms, rising to 0.082 ms including their output and
gather. Counting only time inside the communication kernels would
have missed most of the change.

At four target rows, the combined change saved 0.279 and 0.246 ms.
At three it saved 0.200 and 0.219 ms. At two, only two of three
positions improved in each experiment. Use the new kernel on
two-rail TP4 write reductions that release a dependent and have
4,608, 6,144, 9,216 or 12,288 BF16 elements. These cover both
reductions for three and four target rows. The 6,144-element
path also handles attention on two rows. Selection uses the
message geometry, so other batches with the same sizes can use
the same path. Gathers and the larger trailer-based grid retain
their existing implementations.

The generation wait can finish before the first payload load.
The initial test build omitted the first proof timestamp when
that load succeeded immediately. The corrected kernel records
the first valid proof on block zero, including on the first
read. The bus now counts first-block and landing observations
separately when averaging them. The delivery trace uses the
**last** valid proof for each peer. The CPU clock checks and
full-step comparisons above use independent timestamps.

## Final comparison with adaptive speculation

The release uses source manifest `ef9f5607800393ed` and executable
`e8318df2c79dc94c` on base `a629f38ec83f09f49ba81f27b8e03bfd8fb46b9e`
with local changes. Use the same single deployment template,
workloads and timing as the [initial comparison](#compare-complete-runs).
The data below are development controls. Production stayed offline
through the experiments.

To check the marginal effect of transport, run the interleaved
build followed by the new kernel, then reverse that order. The
single-client code rates went from 64.32 to 64.89 tok/s in one
pair and from 64.35 to 64.68 in the other. Mixed prompts went
from 65.80 to 66.19 and from 65.80 to 66.27 tok/s. At eight
clients, the code rates changed from 162.99 to 163.19 and from
163.04 to 163.06 tok/s.

The separate long code probes agreed with the reference. The
23,645-token input took 9.462 s to prefill and decoded at
66.90 tok/s. Eight simultaneous inputs totaling 19,064 tokens
took 7.120 s to prefill and decoded at 238.53 tok/s combined.

Compare the three corrected release boots to the original three
controls. The decode columns use medians of the per-boot engine
rates. The cold prefill column uses medians of all measured bursts,
in seconds.

| Workload | Clients | Control decode tok/s | Final decode tok/s | Change | Pooled decode tok/s, control → final | Cold prefill s, control → final |
|---|---:|---:|---:|---:|---:|---:|
| Code | 1 | 62.64 | 64.68 | +3.25% | 61.47 → 64.74 | 0.20100 → 0.20195 |
| Mixed | 1 | 64.01 | 66.26 | +3.51% | 63.54 → 66.24 | 0.19865 → 0.19885 |
| Mixed | 4 | 120.95 | 121.41 | +0.38% | 120.10 → 121.31 | 0.28475 → 0.28565 |
| Mixed | 8 | 179.97 | 180.32 | +0.19% | 177.76 → 180.32 | 0.34390 → 0.34475 |
| Code | 8 | 162.65 | 163.06 | +0.25% | 160.63 → 163.03 | 0.38640 → 0.38830 |

The single-client code rates were 64.89, 64.68 and 64.65 tok/s.
The mixed rates were 66.19, 66.27 and 66.26. Median time per
step went from 39.51 to 38.26 ms on code and from 40.36 to
38.99 ms on mixed prompts. The unusually slow second control
boot raises the pooled gains to 5.33% and 4.26% respectively.
The small differences at four and eight clients are inconclusive.
Some proposed and accepted drafts differed at eight clients on
mixed prompts.

The three pairs matched all 357 comparable sequences covering
13,599 generated IDs. Each single-client burst matched attempts
and accepts by depth, with the same totals as in the initial
comparison. The cold probes had zero cached tokens. The four
operation streams matched within every boot, with zero process
swap and the expected binary hashes on every rank.

### Recheck transport and release the waits again

On the updated graph, the transport trace used source manifest
`74bf1ecf49581397` and executable `edd398154f42f211`. All 19,120
messages per rank matched. The largest clock bracket half-width
was 528 ns. At attention reductions the mean interval from kernel
entry through completion increased from 21.95 to 22.41 µs. For
latent reductions it fell from 22.44 to 21.39 µs. The spread
between mean and last proof fell from 3.59 to 0.23 µs and from
3.29 to 0.47 µs. The new warp waits for all three generation
words before proving any payload, so those proof times naturally
cluster. They cannot show how closely the peers arrived on the wire.

Repeat the [dependency experiment](#which-distributed-dependencies-delay-a-speculative-step)
on that source manifest using executable `a2ac00c6d9aff9aa`.
All 32 cold replies and 967,680 live deliveries matched. Across
the 30 interior positions, the graph with all consumer waits
released averaged 37.843 ms. The graph with all waits locked
took 39.452 ms. The ordinary graph took 38.537 ms. The 1.609 ms
difference between the two instrumented schedules includes the
interaction with the diagnostic work. The observed difference
from the ordinary graph was 0.694 ms. Reusing recorded results
requires knowing the answer in advance. Neither number predicts
what a serving implementation can save.

| Group | Mean ms saved when released first | When released last | Wins / 30 first | Wins / 30 last |
|---|---:|---:|---:|---:|
| Low projection gather | 0.168 | 0.261 | 22 | 27 |
| Attention output reduction | 0.471 | 0.721 | 29 | 30 |
| Feed-forward input gather | 0.168 | 0.494 | 25 | 30 |
| Routed latent reduction | 0.416 | 0.629 | 28 | 30 |
| Feed-forward output gather | 0.181 | 0.268 | 26 | 25 |
| Remaining target messages | 0.191 | 0.296 | 26 | 26 |

The two reductions remain the most costly dependencies when
released first and last. Their effects depend on the surrounding
work. Adding the individual savings double-counts overlap.

### Read traffic and rank imbalance

Run the [calibrated counter comparison](#check-that-the-improvement-survives-the-entire-step)
using the final diagnostic, source manifest `db45a52d6dfd14d2` and
binary `0dc0baadf3eb42f8`. Both initial runs passed continuity,
response, operation, binary and swap checks. Repeat the 10 µs boot
with the identical binary because the time **before sampling**
was much longer. Keep all three runs. They used the same 40-step
path and 37 interior start-to-start intervals, including 26
four-row, eight three-row and three two-row intervals.

| Per GPU, per step | 20 µs | 10 µs | 10 µs repeat |
|---|---:|---:|---:|
| Time without sampling, ms | 38.558 | 39.521 | 38.532 |
| Time with sampling, ms | 41.624 | 41.880 | 41.337 |
| Sampled L2 read misses, GB | 7.5453 | 7.5210 | 7.5197 |
| Rate during sampling, GB/s | 181.27 | 179.59 | 181.91 |
| Estimated rate without sampling, GB/s | 195.7 | 190.3 | 195.2 |
| Fraction of 234 GB/s by estimate | 83.6% | 81.3% | 83.4% |
| Difference from continuous reads, ms | 6.313 | 7.380 | 6.397 |
| Time saved vs original control, ms | 1.187 | 0.302 | 1.291 |
| Faster intervals vs original control | 37 / 37 | 33 / 37 | 37 / 37 |
| Target exchanges without sampling, ms | 4.257 | 5.147 | 4.246 |
| Attention time saved, ms | 0.730 | 0.943 | 0.797 |
| Feed-forward input time saved, ms | 0.325 | 0.316 | 0.321 |

Against the preceding interleaved release, sampled read misses
fell by 29.2, 28.1 and 29.4 MB per step. The unprofiled step
improved by 0.191 ms at 20 µs, regressed by 0.782 ms in the
first 10 µs boot and improved by 0.207 ms on the repeat. At
two target rows, the three matched positions averaged a small
regression against the interleaved release in both faster runs.
At four rows, the 26 positions improved by 0.236 and 0.292 ms.

The 20 µs and repeated 10 µs measurements leave about 1.33–1.35
ms of the difference from continuous reads in the experts and
1.27–1.32 ms in the target exchanges. These numbers measure
time relative to streaming the estimated read volume. Cache
hits, writes, computation and overlapping activity affect the
comparison. This hardware does not expose a direct DRAM byte
counter. Saturation of the memory system remains unverified.

The [rank comparison](../tools/hy41/spec_skew.py) uses only the
unprofiled burst on each boot. Supply the calibrated directories
in order. It checks the full cursor path as well as the replies,
widths and proposal counts before comparing different boots.

```bash
python3 tools/hy41/spec_skew.py "$capture20" "$capture10" "$repeat10" \
    --reference "$release/free1.json" --threshold-us 25 50 100
```

At each of the 7,992 target exchanges, identify the shortest
local duration. Count cases where the next shortest duration
exceeded it by at least the threshold. For the same rank,
subtract the median of the three peers' local durations for
the preceding work, for the exchange and for both together.
The preceding interval starts at the previous exchange's end,
or at graph entry for the first gather. Taking local differences
avoids subtracting timestamps from different GPUs.

| Unprofiled burst | Cases at 25 / 50 / 100 µs | Shortest at 50 µs by rank 0 / 1 / 2 / 3 | Extra time before, µs | Less time inside, µs | Combined difference, µs |
|---|---|---|---:|---:|---:|
| 20 µs boot | 90 / 41 / 15 | 13 / 9 / 5 / 14 | 93.17 | 96.75 | −3.89 |
| 10 µs boot | 382 / 208 / 72 | 146 / 10 / 20 / 32 | 93.24 | 97.85 | −4.88 |
| 10 µs repeat | 87 / 51 / 14 | 9 / 6 / 13 / 23 | 88.25 | 91.59 | −3.53 |

The last three columns use the 50 µs cutoff and compute the peer
median separately for each interval. In the slow boot, 178 of the
208 cases occurred on attention and latent reductions. At cursor
119, node 164, rank zero spent an extra 379.55 µs before the
latent reduction and 394.34 µs less inside it. This is consistent
with the other ranks waiting for a late producer. A long exchange
alone cannot identify a slow network link. The cause of the extra
time before the exchange remains unresolved.

## How much do late arrivals cost?

The [clock bounds](../tools/hy41/spec_bounds.py) use one ordering
guarantee of the two TP4 operations in this trace. Every rank
enters the exchange before any rank finishes it. Each sender
must make its payload available to every receiver. Each receiver
must check all three peers before the last block records completion.
The GPU timestamps bracket that work. CPU post returns can occur
after a peer has observed data.

For each exchange, hold out its timestamps. Use the other
exchanges within the chosen radius in the same graph to constrain
the offsets between the four GPU clocks. Propagate the inequalities
through all four ranks, then check that the held-out exchange is
consistent. This assumes locally constant offsets within the
specified error allowance. The check can falsify that assumption.
Passing it does not establish synchronization.

```bash
python3 tools/hy41/spec_bounds.py "$capture20" "$capture10" "$repeat10" \
    --reference "$release/free1.json" --neighbors 4 8 --slack-ns 1000 --clusters
```

All 7,992 checks per capture passed at both radii. At the 50 µs
local cutoff, the shortest exchange started last on all 41 and
51 selected events in the two faster runs and 207 of 208 in the
slower run, under either bound. At radius eight the slow run's
207 events after node zero had mean entry skew between 80.52
and 108.20 µs relative to the median peer. The previous exit
skew was between −12.68 and 15.01 µs.

Group events on each rank when successive entries are at most
10 ms apart, excluding graph starts. In the slow run, 131
events on rank zero spanned 120.28 ms, from the first preceding
exit to the last entry. Steps 21–24 took 168.119 ms including
the interval to the next graph. Those positions took 148.759 ms
on the 20 µs boot. The difference accounts for 19.360 of the
35.649 ms regression over 37 positions. This selection includes
all work at those positions.

### Check recurrence over a longer run

Run the original speculative trace for 14 cold requests with the
same template, code prompt and 100-token budget as above. Use
one fresh world for each diagnostic in this section and the same
rank hash, swap, stream and cold checks as for the timeline.

```bash
hy41_code_burst 14 1 100 series
# After stopping the world
python3 tools/hy41/spec_repeats.py "$log" --reference "$release"
```

The trace used manifest `db45a52d6dfd14d2` and binary
`0dc0baadf3eb42f8` on the same base as the release. The head
also recorded CPU scheduling and cache events. Discard the
conditioning reply. The 13 repeats yielded 481 complete
intervals and 103,415 target exchanges after node zero. Of
351 local leads at 50 µs, 350 were bounded latest at radius
eight with 1 µs slack. The largest cluster contained seven
events. No comparable long cluster recurred.

The initial traces suggested a concentration around 8 ms
modulo 20 ms on each GPU's local timer. In the longer check,
80 of 126 clusters started in the 7–10 ms band, which held
61,715 of 413,660 rank entries. The phase concentration does
not identify its cause. The band and period were chosen after
inspecting the initial traces.

For each selected interval, take elapsed time from the previous
exit to the current exit locally and average the four ranks.
Substitute the median of unselected observations at the exact
same cursor and exchange on the other repeats. All 351 had
matches. This changes the 38.4808 ms mean step by −0.0616 ms.
This retrospective comparison only covers the selected delays.
They explain little of the steady difference from streaming.

### Distinguish host issue, arithmetic and memory pressure

Build `hy41_spec_progress` and run the two cold bursts
`condition` and `free1` described above. The [probe](../tools/hy41/progress.cuh)
runs one thread on a separate CUDA stream, starting with the
second graph launch. It records the SM identity, global timer,
cycle counter, time for 2,048 dependent integer instructions and
the time to check a load on a permuted sequence of cache lines
in a private 128 MiB allocation. The read interval includes
scheduling and address calculation. It cannot measure DRAM
latency in isolation. The probe stops at the graph end marker.

```bash
python3 tools/hy41/spec_progress.py "$log" --reference "$release"
```

On manifest `ca5003478e5ae364`, binary `e38dedf916b35240`,
all 316 probe traces per boot spanned the exchanges and each
rank checked 19,120 transport records. In two boots, the
37 measured intervals per boot produced 27 and 29 leads
after node zero, all bounded latest. The preceding work on
those ranks exceeded the peer median by 82.26 and 107.58 µs
on average. The previous CPU post returned before its local
GPU exit by the central clock estimates. In the current
exchange, the maximum interval from CPU notice through the
last post return was 2.11 and 2.77 µs respectively.

The probe showed no comparable decline in clock rate or
arithmetic progress. Before attention reductions the selected
ranks' mean read intervals were 2.08 and 2.17 µs, versus
1.38 and 1.63 µs on the peers. Before latent reductions they
were 2.42 and 2.60 µs versus 2.40 and 2.49 µs. Only complete
sample periods within the preceding interval enter these means.
A single probe SM cannot identify what delayed each kernel.

### Apply known CPU memory traffic

Use the [AArch64 test program](../tools/hy41/host_pressure.cpp)
only in an isolated diagnostic. Keep the host workers away from
the bus thread. This version used CPU 19 for the bus on rank zero.
Each worker has a separate 256 MiB allocation. Schedule 120 ms
windows of sleeping (I), repeated loads from the same 16 KiB (C)
and the same instructions streaming through the allocation (M).
The command below starts the workers locally on rank zero.
The diagnostic worlds retain the same deployment.

```bash
c++ -O3 -std=c++20 -pthread tools/hy41/host_pressure.cpp -o "$work/host_pressure"
# In each fresh hy41_spec_progress world, with schedules in the order below
# ICMICMIMCIMCICMCIM
# CMICMICIMCIMCMIMCI
# MICMICMCIMCIMICIMC
hy41_code_burst 1 1 100 condition
"$work/host_pressure" 120 "$schedule" 5 6 7 8 > "$log/pressure" &
workers=$!
hy41_code_burst 1 1 100 free1
wait "$workers"
# Stop each world before starting the next. Then compare all three.
python3 tools/hy41/spec_progress.py "$first" "$second" "$third" \
    --reference "$release" --pressure
```

The host program used source and binary prefixes
`c8289791ea79040a` and `3030d1fc0510f3e8`. Two of the three
runs also recorded scheduler and interrupt events. For each
window take the intersection of the workers' actual intervals
on the local monotonic raw clock and discard 2 ms at each end.
Convert those endpoints to rank zero's GPU time using the
transport calibrations. Count a position only if all three
conditions cover it on separate boots. The reduction timings
include the preceding work and delivery, averaged across ranks.
The excess column compares rank zero's preceding work with the
median peer at the same position. The read interval comes from
the independent probe on rank zero.

| Interval | Matched positions | Mean µs, I / C / M | Excess µs, I / C / M | Probe read ns, I / C / M |
|---|---:|---:|---:|---:|
| Attention through reduction | 684 | 183.83 / 183.05 / 189.73 | 2.50 / 0.46 / 12.98 | 1814 / 1819 / 1961 |
| Experts through reduction | 661 | 508.05 / 505.53 / 533.07 | 5.57 / 2.45 / 37.25 | 2438 / 2463 / 2571 |

Nine complete matched step intervals averaged 39.252, 39.379
and 40.904 ms in the same order. These are deliberately
perturbed measurements. They demonstrate a penalty for memory
traffic generated on the host. A separate cluster lasting about
130 ms started while the workers were asleep and crossed into
a streaming window. The earlier spontaneous episode had no CPU
counter recording. Its cause remains open.

## How much more traffic fits during speculative decoding?

The [concurrent reader](../tools/hy41/fill.cuh) measures the
effect of additional traffic at three levels of GPU occupancy.
At each level, the resident control uses the same kernel with
the loads disabled. Resident blocks wait between checks of the
graph completion flag. Active blocks check four 16-byte loads
per thread, 128 threads per block, traversing disjoint stripes
of a private 1 GiB allocation per GPU. A full pass wraps to
the beginning. Every block records its own start and finish
and checks every load. The experiment leaves the 239 messages,
verification, drafting and adaptive acceptance path intact.
The receiving ranks and reader streams all share the same GPU
as the corresponding model partition.

```bash
cmake --build build-hy-release --target hy41_spec_fill -j6
# Start a world with this diagnostic and no PM sampling.
hy41_code_burst 15 1 100 series
# After shutdown
python3 tools/hy41/spec_fill.py "$log" --reference "$release" --stream-gbps 234
```

The diagnostic uses 15 complete replies. Use the same cold
code prompt and token budget throughout. First run 40 steps
to condition the graph. Rotate seven schedules through each
position on the next seven replies, then reverse the order on
the final seven. Each position sees one unloaded step, then
a resident control and a streaming treatment at each grid size
in rotation. Step time includes the gap to the next graph.
Exclude the first and last launch of each reply. This leaves
38 interior launches and 37 complete transitions per rotation.

The build used source manifest `2f4463d4de43a3df` and binary
`ca93b39f3a5f24c5` on the same base revision. All positions,
attempts, accepts, replies and operation streams matched.
The largest block start lag was 13.31 µs. The latest finish
was 38.59 µs after the end marker. The unloaded steps averaged
39.127 ms. The last column divides the paired difference by
the time to read the extra bytes alone at 234 GB/s.

| Blocks per GPU | Resident ms | Streaming ms | Requested GB/step | Added ms forward / reverse | Fraction of serial cost |
|---:|---:|---:|---:|---:|---:|
| 2 | 39.387 | 39.798 | 0.3258 | 0.273 / 0.550 | 29.5% |
| 8 | 39.172 | 42.037 | 1.3609 | 2.864 / 2.866 | 49.3% |
| 32 | 44.734 | 67.201 | 8.1391 | 22.267 / 22.666 | 64.6% |

Concurrency alone has a price. At 32 blocks the resident
control already cost 5.61 ms over the unloaded graph. At eight
blocks the reader added 1.727 ms in expert computation and
0.007 ms inside the target exchanges. The synthetic data have
no consumers in the serving graph. These figures do not give
a corresponding improvement in useful model throughput.

### Count the misses caused by the reader

Use another fresh world with the same diagnostic. Set
`DGPP_HY41_TRACE_STEPS` to the measured steps per burst before startup to record the
calibration pulses. Run eight replies in `series.json` without
sampling, then seven in `pm1.json` with the [counter collector](hy41_projection.md#width-sweep-on-the-release-build)
on all four ranks during the second command. Use a duration
that covers both pulse trains on every sampled burst. The runs
below used 20,900 ms. Supply the four raw files in rank order.

```bash
hy41_code_burst 8 1 100 series
# Start the four collectors, wait for all four to start sampling.
hy41_code_burst 7 1 100 pm1
# After collecting the counters and stopping the world
python3 tools/hy41/spec_fill.py "$log" --reference "$release" --stream-gbps 234 \
    --counters "$work"/rank{0,1,2,3}.raw
```

The initial collector allocated for millisecond intervals even
at 10 µs. The vector then grew during capture. Two 10 µs trials
lost continuity near sample 1.38 million on seven of eight
rank traces. Discard both trials. Reserving storage at the
requested period eliminated these gaps on the next four-rank
capture. The 20 µs collection used collector source and binary
`e11da8e886c3c40e` and `23a564d5d53dd672`. The corrected
10 µs collection used `c6be68444ff7ecd5` and `cfd0acf3a7a80bfb`.
Both used the same inference binary and passed all 28 burst
alignments, the continuity and workload checks.

| Blocks reading | Unsampled ms, 20 / 10 µs boot | Sampled ms, 20 / 10 µs | Sampled read misses GB, 20 / 10 µs | Sampled GB/s, 20 / 10 µs |
|---:|---:|---:|---:|---:|
| Off | 39.258 / 39.620 | 42.176 / 41.981 | 7.5478 / 7.5216 | 178.96 / 179.17 |
| 2 | 39.782 / 39.869 | 42.854 / 42.639 | 7.9136 / 7.8831 | 184.66 / 184.88 |
| 8 | 42.134 / 42.195 | 45.590 / 45.283 | 9.0974 / 9.0533 | 199.55 / 199.93 |
| 32 | 67.270 / 67.760 | 70.313 / 70.161 | 16.1531 / 16.1136 | 229.73 / 229.67 |

The reader runs longer under sampling. The optional paired
estimate subtracts its sampled operand count from measured
misses, adds its unsampled operand count, and divides by
unsampled time. This assumes a miss on every reader sector and
unchanged remaining traffic. With 32 blocks this gives 236.17
and 234.71 GB/s. The measured residual after subtracting reader
operands also increased by 159–173 MB over the unloaded case.
Cache displacement and changes in other traffic matter. Keep
the directly sampled rates separate. At 32 blocks they are
98.2% and 98.1% of the standalone read control. The model
generates tokens more slowly in both cases.

At eight blocks, subtract the resident control at the same
position. For the model exchanges the two sampled miss deltas
were 370.72 and 351.64 MB. Shifting both boundaries by ±5 µs
gives 366.18–370.91 and 335.62–368.05 MB. The unsampled time
differences were +0.125 and −0.037 ms, while under sampling they
were +0.363 and +0.218 ms. The expert interval added 565.55
and 565.37 MB for +1.739 and +1.724 ms unsampled. Reads can
cross boundaries, and sampling changes the duration of a wait.
An intervention that controls when the reader can issue
provides a more direct test of the opportunity.

### Issue extra reads during actual exchanges

Build `hy41_spec_windows` and use the same 15 cold replies,
without counters. Run the following after stopping the world.

```bash
python3 tools/hy41/spec_fill.py "$log" --reference "$release" --stream-gbps 234 --windows
```

Only this diagnostic compiles the two transport kernels with an
activity counter. Block zero signals its entry and clears the
signal just before its completion stamp. Counts for gathers and
reductions are separate. The diagnostic checks exactly 239
entries and balanced exits in every graph, even when the reader
is disabled. Each reader block checks the activity word before
each batch of 8 KiB. A batch can complete after the signal
clears and block zero can finish before another block. The
signal covers the whole exchange on block zero, including
staging and folding. It does not isolate just the NIC transfer.

Use eight blocks for each active condition and the same two
rotations as above. The manifest and binary prefixes were
`69f2ecf6d572f427` and `3fffdebce96dcd08`. All 600 launches per
rank passed. The largest reader start lag and finish overrun
were 4.19 and 9.92 µs. Step means cover 74 paired positions.

| When to issue | Step ms | Requested MB/step | Extra ms vs waiting, forward / reverse | Mean extra ms | Fraction of serial cost |
|---|---:|---:|---:|---:|---:|
| Reader absent | 38.548 | 0 | −0.308 / −0.191 | −0.249 | |
| Resident, waiting | 38.797 | 0 | 0 / 0 | 0 | |
| All exchanges | 39.095 | 159.19 | 0.317 / 0.278 | 0.297 | 43.7% |
| Reductions | 38.962 | 77.10 | 0.095 / 0.235 | 0.165 | 50.0% |
| Gathers | 38.924 | 83.73 | 0.101 / 0.152 | 0.126 | 35.3% |
| Outside exchanges | 41.268 | 957.25 | 2.445 / 2.495 | 2.470 | 60.4% |
| Throughout | 41.607 | 1122.51 | 2.827 / 2.792 | 2.810 | 58.6% |

Reading 159.19 MB separately would take 0.680 ms at 234 GB/s.
The measured cost during exchanges was 0.297 ms over waiting
and 0.547 ms over leaving the reader out. This leaves just
0.133 ms compared with the separate read, even if every byte
is useful and remains cached until consumption. The two orders
agree on the advantage of issuing during exchanges over issuing
outside them. The difference between reductions and gathers
is less reliable. The two orders disagree on their ranking.

### Fetch the next real router during the attention reduction

Two temporary builds tested the actual BF16 router weights on
all 41 attention reductions that feed routed layers. At graph
capture, identify the next grouped router dot product and pass
its 512 × 3,072 matrix address and a line count to the reduction.
After staging and releasing dependent kernels, issue one L2
prefetch instruction per 128-byte line, in stripes across the
grid. Check for the prefetch in the GPU disassembly. In the
first build the eight reduction warps per block issued the
hints before polling. In the second, two additional warps
issued hints while the original eight polled. All warps
participated in the same block barriers. Within each build
the control used eight warps and issued no hints.

Each run used one conditioning reply and 16 cold code replies,
100 tokens each. Rotate the four schedules across positions
and replies and reverse the order on sweeps two and four.
Use 37 complete interior transitions per sweep, 148 pairs per
treatment. All 680 launches on each rank matched the expected
schedules, widths, cursor movements and proposal statistics.
The manifests and binaries were `e7de219f8df1048e` /
`2d50b2fa2ce3c110` and `b576d018cb16cfbd` / `91988d31d00b7f64`.

| Issuing warps | MiB per layer | Reduction Δms | FFN input Δms | Expert interval Δms | Whole step Δms | Faster pairs |
|---|---:|---:|---:|---:|---:|---:|
| Polling | 0.5 | +0.113 | −0.037 | −0.050 | +0.043 | 44 |
| Polling | 1.5 | +0.248 | −0.074 | −0.091 | +0.089 | 31 |
| Polling | 3 | +0.407 | −0.122 | −0.130 | +0.211 | 16 |
| Additional | 0.5 | +0.113 | −0.033 | −0.042 | +0.069 | 51 |
| Additional | 1.5 | +0.223 | −0.059 | −0.081 | +0.114 | 28 |
| Additional | 3 | +0.321 | −0.088 | −0.131 | +0.169 | 18 |

All deltas subtract the corresponding within-build control.
The whole step includes the other intervals and the gap to the
next graph. In both builds the following work got faster, but
the extra time in the reduction exceeded those savings. Keep
both changes out of serving. Separating the issue instructions
from polling still leaves contention and a final block barrier.

## How much routed work goes to discarded drafts?

Use the [suffix experiment](../tools/hy41/spec_suffix.cuh)
only with identical, serial, cold, greedy replies in a private
diagnostic world. It uses the outcome of a previous complete
verification at the same position. This information is
unavailable to a live request.

```bash
cmake --build build-hy-release --target hy41_spec_suffix -j6
export DGPP_HY41_SUFFIX_REPLAY=${DGPP_HY41_BURST_STEPS:-40}
args=(--config deploy/cluster_hy4.1-flash_bf16_w4.example.json
      --bin "$PWD/build-hy-release/hy41_spec_suffix" --log-dir "$log")
scripts/dgpp-cluster up "${args[@]}"
hy41_code_burst 18 1 100 series
scripts/dgpp-cluster down "${args[@]}"
unset DGPP_HY41_SUFFIX_REPLAY
python3 tools/hy41/spec_suffix.py "$log" --reference "$release"
```

Condition the scheduler with one reply. Record every cursor
advance of the second reply. Keep the first target row and one row for
each accepted draft, including the row that predicts the next
target token. In graph clones, mark every later row as padding
only for the routed tile builder and ordered accumulation.
This keeps the original attention, router dots and shared
expert work. Each expert still used by a retained row remains
in the tile list. The skipped rows get a zero routed result.
The verifier, all 239 exchanges and the subsequent DFly block
run on the original widths. Check the entire reply, all
cursor advances, attempts and accepts, including the steps
outside the timing window.

Use one schedule per request, in four orders with every
schedule at each place once. The [analyzer](../tools/hy41/spec_suffix.py)
pairs the same position within each sweep. The manifest and
binary were `892a124ec8aa3888` and `1b9ba7be97bb8a29` on the
same base revision. All 720 launches per rank passed. The
engine means include all 40 decode steps per measured request.
The interior means cover 148 complete start-to-start intervals
per schedule. Positive savings favor skipping.

| Layers still processing all rows | Mean engine step ms | Interior ms | Expert interval ms | Step savings by sweep, ms |
|---|---:|---:|---:|---|
| 41, control | 38.277 | 38.466 | 19.629 | |
| 0 | 33.464 | 33.450 | 14.694 | 5.030, 5.076, 5.068, 4.889 |
| 14 | 35.426 | 35.505 | 16.717 | 3.005, 2.927, 2.995, 2.916 |
| 28 | 36.946 | 37.069 | 18.249 | 1.419, 1.379, 1.401, 1.389 |

| Discarded rows | Pairs | Step ms saved across 41 / 27 / 13 routed layers |
|---:|---:|---|
| 0 | 56 | 0.041 / 0.090 / 0.072 |
| 1 | 44 | 4.405 / 2.643 / 1.204 |
| 2 | 16 | 7.947 / 4.483 / 2.031 |
| 3 | 32 | 13.095 / 7.662 / 3.664 |

Every treatment shortened all 92 pairs where the suffix was
nonempty. The 56 pairs with nothing removed show the size of
the residual difference between cloned and ordinary graphs.
Across all positions, skipping from the first routed layer saved
5.016 ms, of which 4.935 ms came from the expert intervals.
This is an opportunity to avoid traffic. It does not measure an
increase in bandwidth or predict a gain from any real scheduler.
A false prediction can require another complete verification step.

### Predict survival using information available before verification

A separate four-rank diagnostic recorded the three proposals,
confidence logits, and two largest corrected scores on each
vocabulary shard. Compute the top two by score over distinct
vocabulary entries. Preserve ties. Check that the shard with
the global maximum supplied the selected ID, taking the first
shard on ties. Also check the recorded proposals, confidences
and target verdicts across all four ranks.

Use one client, greedy sampling, the shipped adaptive scheduler
and 64 output tokens per request. Visit code, prose, chat, math
and JSON for each prompt index in the
[load generator](../scripts/serve_load.py). Vary the prompt
index explicitly, since repeating a single-client class keeps
its prompt fixed. Fit on indices 4–11 and hold out 0–3. The
probe used manifest `bb64c57641dcc9ba` and binary
`e015645570450daa`. Its 60 cold requests produced 3,780
committed decode tokens in 1,655 steps. Use these traces for
prediction error only. The extra reduction for the second
largest score changes the cost of the vocabulary scan.

Concatenate the accepted target winners, including each
step's bonus. At the next decision compare the previous
step's proposals with this continuation, even for positions
the scheduler left unverified. Match the observed number of
accepted proposals at each chosen depth. Omit the first
decision and positions with fewer than four remaining output
tokens. This leaves 1,010 training and 501 held-out decisions.

Fit a logistic model for each proposal conditional on the
preceding prefix having survived. Use one set of coefficients
across all three depths. Stop adding training examples at the
first mismatch in each block. Use a summed log likelihood
with a penalty of 0.005 times the squared coefficient norm,
including the intercept. Multiply the predicted conditional
probabilities to estimate each prefix's survival. Average
the squared error over all three prefix lengths and all held-out
decisions, giving every decision equal weight.

| Predictor | Training error | Held-out error |
|---|---:|---:|
| Raw confidence | 0.20187 | 0.20244 |
| Recalibrated confidence | 0.13396 | 0.13471 |
| Corrected top-two gap | 0.13387 | 0.13837 |
| Confidence and corrected top-two gap | 0.12112 | 0.12403 |
| Confidence and gap between the best two shard winners | 0.12625 | 0.12536 |

The last predictor needs only the existing four winner records.
It overstates the gap if both leading tokens lie on one shard.
For a prospective test, use the fitted conditional logit
`0.469 × confidence + 0.127 × shard_gap − 1.708`. For each
prefix length `d` from zero through three, divide one plus the
sum of its prefix survival probabilities by `28 + 4.2 × d`
ms. Select the largest rate with ties favoring less work.
The price approximates the measured scalar graph times. This
comparison of predictions at recorded positions cannot account
for how changed decisions move the next cursor.

### Change verification depth during live generation

The first live test used only the best score from each shard,
with all three corrections and the greedy target verifier still
active. After the initial draft, select the prefix using the
calibrated rates above. Alternate which policy goes first in
successive pairs on the same boot. Replay the 20 held-out
prompts and add indices 12–15 in each class. These 20 additional
prompts were absent from both the fit and the prediction
comparison. Finish with four pairs of 100-token code requests.
The diagnostic used manifest `4ff7c3b9853093ba` and binary
`c8c4f2a04da7ab15`. Across 88 replies the ranks matched on
all 2,530 steps. The paired runs matched the 2,916 committed
decode IDs and output text. The initial output token comes
from prefill. Verify that every policy decision selected the
expected graph on the next step, including depth zero.

The 40 short pairs used 2,520 committed decode tokens per arm.
Unaccepted verification rows fell from 1,104 to 794, but the
number of target passes grew from 1,085 to 1,109. Pooled
single-client engine decode rose from 62.51 to 63.70 tok/s.
Median cold prefill was 0.1879 and 0.1888 s respectively. The
candidate won 29 pairs, including 15 of the 20 new prompts.
The latter rose from 63.28 to 64.27 tok/s with cold prefill
of 0.1809 and 0.1804 s. On JSON, unaccepted rows stayed at
90 while the number of passes rose from 153 to 156.

The 100-token code probes **lost all four pairs**. Each
candidate request needed 44 passes instead of 40. Decode
went from 64.47 to 63.67 tok/s, with median cold prefill
of 0.19975 and 0.19970 s. To diagnose the loss, compare
segments between successive output positions that both
policies visited. Count positions from the first decode
token. In the first pair the four extra passes occurred
in the segments starting at offsets 52, 58, 87 and 96.
At offset 96 only three output tokens remained. All three
drafts matched the continuation in the original trace,
including an extra token beyond the output cap. The
candidate chose one draft and needed another complete
pass for the last token. The revised policy accounts for
the output budget before selecting its last graph.

## Scalar verification using the existing shard winners

The [draft kernel](../src/models/hy41/dfly.cu) reads the four
corrected scores from the table already used for each winner.
It writes the difference between the highest and second highest
scores alongside the pinned proposal mirror in physical slot
order. Ties give zero. Reusing a slot for eager or batched
drafting invalidates the observation. The confidence head and
token selection are unchanged. No extra transfer or kernel is
required.

The [engine](../src/engine/graph_engine.hpp) reads the gap only
after waiting for that slot's confidence publication. The
[scalar policy](../src/models/hy41/verify.hpp) uses the
calibration above on TP4 with three proposals, adaptive
per-request scheduling, at most eight configured slots and
a known output budget. The cost at other scheduler settings
uses `base_ms + 2` for the first row and `0.525 × row_ms` for
each optional row. A prefix that can finish the request takes
priority if its expected rate exceeds the configured reservation.
The target pick counts toward the cap. Preserve the previous
decision for missing scores, sampled requests, scheduling hooks
and explicit best-option scheduling. A batch can return to a
scalar graph during its tail.

### Reproduce the policy comparison

Compare release servers on the same deployment. Keep the
control and candidate in separate boots. In each boot use
the code and mixed workloads from the
[complete runs](#compare-complete-runs), then add the
[paired sweep](../tools/hy41/spec_policy.py) below. Run the
candidate first. For the second pair reverse boot order and
append `--long` to the sweep and comparison commands. Run
each comparison after both servers have stopped. Check rank
hashes, swap and operation streams on each boot.

```bash
python3 tools/hy41/spec_policy.py run 127.0.0.1 18741 "$log/diverse.json"
python3 tools/hy41/spec_policy.py compare "$previous/diverse.json" "$candidate/diverse.json"
```

The first sweep tests all five classes at eight distinct prompt
indices per class with 64 output tokens. It then tests prompt
zero in each class with 256 tokens. The second sweep uses the
same eight indices for code and JSON with 256 tokens, except
for code indices 1–3 at 512 tokens. A previous control at
256 tokens produced no visible function or class for the
LRU module. Discard that boot.
Keep the validation enabled and use the same budgets in both
arms of the replacement pair. Report each budget separately. All
comparisons require cold prompts, equal generated text and
completion counts, and agreement between decode tokens and
the request budget. Different schedules can change the number
of verified rows, the cursor path and the number of passes.
Use engine decode time and committed decode tokens over the
whole request for this comparison. Count rejected rows as
attempts minus accepts. Exclude the first output token from
decode throughput. Report cold prefill separately.

To assess sensitivity to the prompt mix, resample entire
pairs with replacement within each class, holding the size of
each class fixed. Compute the percentage change in pooled
engine decode for 10,000 draws with seed 151. These percentiles
describe variation across prompts within the measured boots.
They do not capture variation between server restarts.

### Compare cursor paths

Use a separate `hy41_spec_trace` build of each policy. Leave
the calibration and replay variables unset. After starting each
world, run both sweeps in order without any intervening requests.
Check that the total expected number of launches fits the
diagnostic capacity of 4,096 per rank. Stop the world and check
its operation streams before starting the other build.

```bash
python3 tools/hy41/spec_policy.py run 127.0.0.1 18741 "$log/diverse.json"
python3 tools/hy41/spec_policy.py run 127.0.0.1 18741 "$log/long.json" --long
# After both worlds have stopped
python3 tools/hy41/spec_paths.py "$previous" "$candidate" --sweep --focus code/0/256
```

The [cursor comparison](../tools/hy41/spec_paths.py) splits
each matched reply at every output offset reached by both
policies. Offsets count decode tokens from zero. A segment can
contain different numbers of graph launches. Charge the gap to
the following graph to its predecessor. End the measurement at
the end of the final graph. Clip its cursor to the committed
output length while retaining its entire cost. Sum intervals
locally on each rank and average the four totals. Every segment
contributes once. Group by the change in number of passes first,
then by the number of target rows if passes agree. The groups
attribute time along the measured paths. They cannot show how
a different decision at an unvisited position would have performed.

### Release controls with adaptive speculation

Both releases used `a629f38ec83f09f49ba81f27b8e03bfd8fb46b9e`
with local changes. The previous manifest and executable hashes
begin with `ef9f5607800393ed` and `e8318df2c79dc94c`. The
candidate used `5f758de426894a4c` and `f993e84d313e54ad`.
These are development measurements with production offline.
Each boot ran the same four-node template with depth-three DFly
and greedy decoding. The ranks agreed on the executable, had
zero swap and produced identical operation streams within each
boot. Pool committed engine decode tokens over total engine
decode time. Use the median cold prefill time in seconds.

Across 40 short replies, 34 were faster. Rejected proposals
fell from 1,096 to 805. The 2,520 committed decode tokens
required 1,090 and 1,109 target passes respectively. The mean
step fell from 37.108 to 35.579 ms. Both halves of the prompt
set improved, by 2.90% on indices 0–3 and 2.12% on 12–15.
These prompts were held out of fitting. They were also used
in the earlier live comparison.

At 256 output tokens the first sweep has only one prompt per
class. Chat gained 8.19%, while code lost 4.17% and JSON lost
1.07%. The code request went from 91 to 101 passes even as
rejected proposals fell from 75 to 53. Fewer rejected drafts
alone do not predict faster decoding.

| Single client, output limit | Pairs | Candidate faster | Decode tok/s, previous → candidate | Median cold prefill s, previous → candidate | Passes, previous → candidate |
|---|---:|---:|---:|---:|---:|
| First sweep, 64 | 40 | 34 | 62.303 → 63.867 | 0.18755 → 0.18645 | 1,090 → 1,109 |
| First sweep, 256 | 5 | 3 | 64.225 → 65.243 | 0.19700 → 0.19780 | 531 → 548 |
| Second sweep, 256 | 13 | 13 | 74.517 → 77.069 | 0.19820 → 0.18530 | 1,084 → 1,107 |
| Second sweep, 512 | 3 | 3 | 67.813 → 71.904 | 0.19950 → 0.19770 | 565 → 575 |

The prompt resampling interval for the 64-token gain of 2.51%
was +1.61% to +3.43%. Keep both sweeps separate. The second
control boot also slowed on the mixed prompts, including at
four and eight clients. Code index zero appeared at 256 tokens
in both sweeps. On the second pair it improved from 69.17 to
69.93 tok/s. The previous scheduler used 95 passes this time.
The candidate again used 101. The adaptive scheduler carries
state between requests and the preceding workload changed.
The two pairs alone cannot distinguish scheduler effects from
run-to-run variation.

| Repeated workload | Clients | Previous decode tok/s by boot | Candidate decode tok/s by boot | Pooled decode tok/s | Median cold prefill s |
|---|---:|---|---|---|---|
| Code, 100 | 1 | 64.68, 64.56 | 65.19, 64.91 | 64.62 → 65.05 | 0.19970 → 0.20040 |
| Code, 48 | 8 | 163.27, 163.00 | 164.94, 164.18 | 163.13 → 164.56 | 0.38420 → 0.38570 |
| Mixed, 32 | 1 | 66.26, 64.04 | 71.07, 70.80 | 65.13 → 70.93 | 0.19885 → 0.19740 |
| Mixed, 32 | 4 | 121.19, 118.32 | 122.80, 122.19 | 119.74 → 122.49 | 0.29440 → 0.28365 |
| Mixed, 32 | 8 | 180.35, 174.65 | 181.93, 181.42 | 177.45 → 181.67 | 0.34275 → 0.34275 |

### Read volume over the complete reply

Rerun the [calibrated counter experiment](hy41_projection.md#measure-read-misses-in-each-speculative-interval)
on a cold 100-token code reply per policy. Use a conditioning
request before each plain and sampled pair. Match the plain
and sampled path **within** each boot. Use the full interval
from graph entry to final graph exit on each GPU, including
inter-graph gaps and excluding the calibration pulses. Count
99 committed decode tokens. The earlier trace used manifest
`db45a52d6dfd14d2` and executable `0dc0baadf3eb42f8`. The new
trace used `5b5ecb40ad55a9d0` and `19cc9dde541e2d49`. Keep
the slow initial 10 µs boot and its repeat.

| Policy | Period | Passes | Plain ms | Sampled ms | L2 read misses GB per GPU | GB/token | Sampled GB/s | Estimate without sampling, GB/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Previous | 20 µs | 40 | 1,540.812 | 1,660.537 | 300.776 | 3.038 | 181.13 | 195.21 |
| Previous | 10 µs | 40 | 1,576.155 | 1,669.746 | 299.806 | 3.028 | 179.55 | 190.21 |
| Previous | 10 µs repeat | 40 | 1,539.059 | 1,649.940 | 299.759 | 3.028 | 181.68 | 194.77 |
| Candidate | 20 µs | 43 | 1,527.749 | 1,655.020 | 295.453 | 2.984 | 178.52 | 193.39 |
| Candidate | 10 µs | 43 | 1,525.207 | 1,637.483 | 294.427 | 2.974 | 179.80 | 193.04 |

Dividing the sampled volume by the time without sampling
assumes sampling does not change that volume. This gives
82.5–82.6% of the 234 GB/s read control for the new schedule.
Its read volume per token fell about 1.8%. There is no
demonstrated increase in bandwidth. These read misses exclude
writes and cannot establish saturation of DRAM.

Compare the **unprofiled** portions of those traces across
policies with the cursor comparison. Supply the calibrated
directories and a cold release response with identical text.

```bash
python3 tools/hy41/spec_paths.py "$previous" "$candidate" "$release/free1.json"
```

| Change across a shared output range | Ranges | Passes | Target rows | ms saved, 20 µs / 10 µs / 10 µs repeat controls |
|---|---:|---|---|---|
| Same passes, fewer rows | 16 | 20 → 20 | 76 → 52 | 98.94 / 117.35 / 97.71 |
| More passes | 3 | 6 → 9 | 19 → 23 | −84.67 / −72.10 / −85.25 |
| Same counts | 14 | 14 → 14 | 50 → 50 | −1.21 / 5.69 / 1.39 |
| Total | 33 | 40 → 43 | 145 → 125 | 13.06 / 50.95 / 13.85 |

The same three ranges needed extra passes in every comparison.
They covered offsets `[52,57)`, `[58,62)` and `[85,93)`.
Relative to the two faster controls, the new schedule saved
60.62–61.67 ms inside expert intervals over the entire reply.
Target exchanges cost an extra 9.68–10.09 ms, drafting cost
7.99–8.04 ms more and other intervals cost 29.70–29.89 ms more.
In the slow control the exchange difference reversed sign.
Per-step averages conceal the cost of the three additional
passes, each with 239 exchanges.

### Trace both prompt sweeps

Use the two trace binaries above with sampling disabled. Run
the previous build first. Unlike the separate release boots,
each trace covers both sweeps without a restart. All 61 replies
matched their respective releases on prompts, output text and
completion counts. On the previous build 56 matched on pass count
and 56 on proposal statistics. On the candidate 61 matched on
pass count and 58 on proposal statistics. The following totals
apply to the traces themselves.

| Single client, output limit | Replies | Passes | Target rows | Expert ms saved | Exchange ms saved | Draft ms saved | Other ms saved | Total ms saved |
|---|---:|---|---|---:|---:|---:|---:|---:|
| First sweep, 64 | 40 | 1,084 → 1,109 | 3,678 → 3,327 | 1,221.23 | −60.00 | −76.92 | −231.71 | 852.60 |
| First sweep, 256 | 5 | 531 → 548 | 1,766 → 1,603 | 543.19 | −48.21 | −51.73 | −153.69 | 289.56 |
| Second sweep, 256 | 13 | 1,080 → 1,107 | 4,087 → 3,958 | 397.44 | −84.55 | −82.29 | −246.44 | −15.84 |
| Second sweep, 512 | 3 | 565 → 575 | 1,988 → 1,849 | 509.82 | −30.89 | −31.14 | −67.61 | 380.18 |

At 256 tokens in the second sweep the gain observed in the
release comparison disappeared. The control trace ran at
77.13 tok/s and the candidate at 77.10 tok/s, with cold
prefill of 0.1865 and 0.1871 s. Twenty-seven extra passes
consumed the savings on expert work.

The first code prompt appeared twice. In both traces it needed
91 passes with the previous policy and 101 with the candidate.
The candidate spent 164.81 and 166.38 ms longer. At equal
pass counts, segments with fewer target rows saved 135.20 and
127.25 ms. Nine segments with ten added passes cost 291.14
and 285.97 ms. Five of the same later ranges occurred in both
traces at offsets `[101,105)`, `[120,126)`, `[184,191)`,
`[196,212)` and `[212,220)`. The matching ranges provide
specific positions for testing a decision rule that considers
the cost of reaching the next position.

### Remeasure discarded work on the new path

Repeat the [discarded draft experiment](#how-much-routed-work-goes-to-discarded-drafts)
with 43 steps and the candidate's cold release reference.
This build used source manifest `00869f1353097261` and executable
`776cd1b0081384fe`. The 18 replies matched on all 774 launches
per rank. The four sweeps contain 160 matched interior positions
per treatment, including 68 with a nonempty discarded suffix.

| Layers before masking | Engine step ms | Interior ms | Expert ms | Interior saving ms |
|---|---:|---:|---:|---:|
| 41, control | 35.376 | 35.454 | 16.771 | |
| 0 | 32.713 | 32.699 | 14.017 | 2.755 |
| 14 | 33.827 | 33.859 | 15.151 | 1.595 |
| 28 | 34.683 | 34.742 | 16.022 | 0.712 |

Each masking treatment shortened all 68 intervals that had
discarded rows. With no rows removed, the difference was
−0.034 to −0.040 ms. On the previous path the earliest mask
had saved 5.016 ms per interior step. The two schedules take
different numbers of steps, so compare complete requests when
estimating the remaining opportunity. Multiplying the change
in mean engine step by the measured pass count gives about
193 ms on the previous schedule and 115 ms on the candidate.
These use future outcomes and retain the original pass count.
They measure only the tested expert work. A live policy can
also lose time by introducing additional passes.

### Alternate policies in a single server process

The [paired diagnostic](../tools/hy41/spec_trace.cu) wraps the
host accessor for the score gaps. On the control arm it returns
a null pointer, selecting the previous rule. The other arm uses
the same pointer as the release. Both arms compute and publish
the same type of scores and use the same verifier. This isolates
the scheduling decision. Use separate builds to test the total
effect of adding score publication.

Use cold, single-client greedy requests in a private world.
Leave calibration and replay variables unset. Every eager first
draft invalidates the scores and begins a new request. There must
be exactly one host read per scalar decode step. Each group of
four replies uses control, candidate, candidate, control, so the
order reverses after each pair. Carry the same running adaptive
state across requests. Check every rank's recorded arm and request
number for each step before pairing the paths. The two sweeps
together must fit 8,192 launches on each rank.

```bash
cmake --build build-hy-release --target hy41_spec_pair -j6
args=(--config deploy/cluster_hy4.1-flash_bf16_w4.example.json
      --bin "$PWD/build-hy-release/hy41_spec_pair" --log-dir "$log")
scripts/dgpp-cluster up "${args[@]}"
python3 tools/hy41/spec_policy.py run 127.0.0.1 18741 "$log/diverse.json" --paired
python3 tools/hy41/spec_policy.py run 127.0.0.1 18741 "$log/long.json" --paired --long
scripts/dgpp-cluster down "${args[@]}"
python3 tools/hy41/spec_paths.py "$log" --paired --focus code/0/256
```

This control used source manifest `6aee9506cfc51c8f` and
executable `4cc3bc2ccc7dbbac` on the same revision. The four
ranks agreed on all 6,596 assignments. All 122 replies matched
their release references on prompts, generated text and counts.
The previous policy reproduced the exact pass count on 53 of
61 replies and the candidate on 61.

| Single client, output limit | Candidate faster | Previous → candidate decode tok/s | Median cold prefill s | Passes | Rejected proposals |
|---|---:|---|---|---|---|
| First sweep, 64 | 33 / 40 | 62.450 → 63.785 | 0.18860 → 0.18855 | 1,084 → 1,109 | 1,106 → 807 |
| First sweep, 256 | 3 / 5 | 64.077 → 65.183 | 0.19810 → 0.19860 | 531 → 548 | 491 → 328 |
| Second sweep, 256 | 8 / 13 | 77.135 → 77.014 | 0.18610 → 0.18620 | 1,078 → 1,107 | 766 → 643 |
| Second sweep, 512 | 2 / 3 | 70.485 → 71.799 | 0.20140 → 0.19980 | 564 → 575 | 458 → 316 |

The 64-token improvement was 2.14%, with prompt resampling
percentiles of +1.22% and +3.09%. The 20 pairs with the control
first went from 63.21 to 64.24 tok/s. The other 20 went from
61.71 to 63.34 tok/s. Both orders reproduced the code index
zero regression at 256 tokens. Nine segments required ten extra
passes and cost 286.88 and 288.01 ms. The two net penalties
were 162.04 and 163.57 ms.

The second sweep alternates code and JSON, so within that
sweep each class always had the same order. To reverse every
pair, start a fresh world with the identical binary and run
only the long sweep. The first sweep has 45 pairs. Omitting
it flips the starting arm. Keep the two observations of each
prompt together when resampling.

```bash
# Use a fresh log directory for the second boot.
python3 tools/hy41/spec_policy.py run 127.0.0.1 18741 "$repeat/long.json" --paired --long
# After stopping the second boot
python3 tools/hy41/spec_paths.py "$log" --paired --repeat-long "$repeat"
```

All four ranks matched the additional 3,329 assignments and
passed the executable, zero swap and operation stream checks.
Both policies produced the same replies across both orders.
Pool the two observations of each prompt in the table below.
The 256-token set contains five code and eight JSON prompts.
The 512-token set contains three code prompts.

| Single client | Pairs | Previous → candidate decode tok/s | Median cold prefill s | Passes | Change | Prompt resampling interval |
|---|---:|---|---|---|---:|---:|
| 256, code | 10 | 71.983 → 71.316 | 0.18000 → 0.18200 | 919 → 970 | −0.93% | |
| 256, JSON | 16 | 80.710 → 81.133 | 0.19220 → 0.19200 | 1,240 → 1,244 | +0.52% | |
| 256, combined | 26 | 77.114 → 77.054 | 0.18620 → 0.18690 | 2,159 → 2,214 | −0.08% | −0.82% to +0.64% |
| 512, code | 6 | 70.544 → 71.842 | 0.20035 → 0.20020 | 1,130 → 1,150 | +1.84% | −0.04% to +3.90% |

Over 6,630 committed decode tokens per policy at the 256-token
limit, the candidate removed 242 rejected proposals and added
55 passes. The measured traces saved 799.49 ms inside expert
intervals and spent 157.57 ms more in target exchanges,
151.66 ms more in the draft and 557.73 ms more elsewhere.
The traces show a 67.47 ms net loss. The independent engine
timers show 67.60 ms. Code accounted for 51 of the 55 additional passes.
The code index zero control took 92 passes on the last boot
and the candidate again took 101.

The short-prompt gain survived the within-boot test. The long
256-token gain from the original release comparison did not.
Three distinct 512-token prompts are too few to infer a general
gain. The next decision to test is how to price a skipped draft
when it would have reached a more productive next cursor. A test
needs the proposals at those skipped positions. The existing
traces can identify where to look but cannot recover all of
those proposals.

## Measure proposals at skipped positions

Use `hy41_spec_positions` for two private TP4 worlds. The first
alternates ordinary greedy verification with a diagnostic that
executes all three draft corrections but verifies only the target's
next token. This exposes the draft at every possible cursor. Use
the one-row runs to recover decisions only. All costs come from
speculative decoding. Run the second world with
`DGPP_HY41_COMPARE_CONTINUATION=1` for the two live policies.
Use the same cluster commands as in the
[paired test](#alternate-policies-in-a-single-server-process),
stopping each world before analyzing it.

```bash
cmake --build build-hy-release --target hy41_spec_positions -j6
# First world, no comparison flag
python3 tools/hy41/spec_positions.py run 127.0.0.1 18741 "$positions/positions.json"
# After shutdown, use an independent paired trace for graph costs
python3 tools/hy41/spec_positions.py analyze "$positions" "$calibration"
python3 tools/hy41/spec_continuation.py train "$positions"
# Second world, comparison flag set before boot
python3 tools/hy41/spec_policy.py run 127.0.0.1 18741 "$live/diverse.json" --paired
python3 tools/hy41/spec_policy.py run 127.0.0.1 18741 "$live/long.json" --paired --long
# After shutdown
python3 tools/hy41/spec_continuation.py check "$live" "$positions"
```

These controls used base revision
`a629f38ec83f09f49ba81f27b8e03bfd8fb46b9e` with local edits.
The first world used source manifest `2927c786bf6fa016` and executable
`f7ce6693e50f6841`. The second used `66cf156486395000` and
`51efc806c160fee3`. These are SHA-256 prefixes. Each world ran
alone, with cold requests, four matching operation streams and
zero swap on the checked executables before and after the run.

All 82 pairs matched on text and committed IDs. The one-row path
exposed 3,137 previously unseen positions out of 5,550. At all
2,413 shared positions the proposals, confidence, gaps, decisions
and number of committed tokens agreed. Replaying the ordinary
policy from the complete trace recovered all 82 paths.

Price a graph with one to four target rows at 27.419, 31.480,
35.811 or 40.560 ms, the respective medians of 206, 1,134,
1,229 and 4,027 observations in the earlier paired control.
Let `m[i]` count matching proposals starting at cursor `i`, leaving
one token for the target. For each draft depth `d` from zero to
three, add the price of the graph with `1 + d` rows to the minimum
remaining cost at `i + 1 + min(d, m[i])`. Work backwards from
zero at the end of the reply. This uses knowledge of future tokens
and assumes the same greedy continuation at every reachable cursor.
It bounds savings under the fixed prices only.

The recorded paths cost 86.945 modeled seconds across the 82
prompts. With perfect knowledge the paths cost 76.306 seconds.
For the 256-token code prompt at index zero the optimal path uses
85 passes against 101 recorded. At offset 71 all three drafts
were correct. Taking only two would have reached a better next
position and saved 22.67 modeled ms given optimal later choices.

### Test the estimate during live generation

Fit a logistic model of conditional acceptance and a linear
estimate of the value of reaching the next position. The latter
uses differences of the minimum remaining cost on training data.
The live policy sees the three scores, shard gaps and up to four
tokens of matching or conflicting context from already committed
history. It preserves the first and final decisions. The fitting
command needs NumPy. Training used 40 short prompts with indices
4–11. Cross-validation held out one index at a time across
all five classes. At fixed prices the candidate saved 339 ms of
40.304 seconds in cross-validation and 181 ms of 39.920 seconds
on 40 separate short prompts.

The live check independently recomputes the depth from each
prefix and checks token IDs and scores against the complete trace
where available. All four ranks agreed on 6,731 decisions each.
The 2,948 observations covered by the reference matched exactly.

| Single client, output limit | Pairs | Previous → candidate decode tok/s | Median cold prefill s | Passes | Rejected proposals |
|---|---:|---:|---:|---:|---:|
| 64, five classes | 40 | 63.858 → 64.096 | 0.18730 → 0.18850 | 1,109 → 1,127 | 808 → 675 |
| 256, five classes, index zero | 5 | 65.252 → 65.715 | 0.19800 → 0.20010 | 548 → 552 | 328 → 271 |
| 256, code and JSON | 13 | 77.082 → 77.502 | 0.18560 → 0.18670 | 1,107 → 1,116 | 643 → 533 |
| 512, code | 3 | 71.894 → 70.444 | 0.19950 → 0.19950 | 575 → 597 | 316 → 293 |

The two 256-token sets overlap on code and JSON at index zero.
The code case improved from 70.07 to 71.88 and from 70.04 to 71.73
decode tokens/s, both times at 101 passes. Across the 40 short
prompts and the 13 longer code and JSON prompts, the respective
95% prompt resampling ranges for throughput change were −0.35%
to +1.08% and −0.25% to +1.30%.

All three 512-token code replies slowed down. The 22 extra passes
outweighed the reduction from 37.084 to 36.452 ms per pass. Pricing
the actual widths using the independent medians predicted a 398 ms
loss over these replies, compared with roughly 439 ms measured.
Fewer rejected drafts alone do not guarantee faster replies. Keep
the continuation policy confined to the diagnostic executable.

## Why full weight staging lost

For each of 41 layers the original paired output projection starts
loading the first 1,024 packed columns while the peers sum the
latent activations. It waits before reading the activations. The
alternative loads all 1,536 packed columns, reconstructs BF16
values and saves them in shared memory before that wait. The
matrix products and BF16 rounding order are unchanged. The
experiment changes the scheduling and temporary storage.

The report splits the step at the last local reduction write and
at the next gather's entry. The interval labelled `FFNOutput`
therefore includes every unfinished block and the handoff to that
gather. Use the combined reduction and projection time to check
whether moving the boundary helps.

Each run used two initial controls and four balanced sweeps of
four arms on a cold, one-client 100-token code prompt. All 18
replies took 43 steps with adaptive DFly. The report checks text,
positions, graph widths, accepts and the four rank traces. Pair
the same 40 interior steps in each sweep. Include every step in
the independent engine timings.

Disassembly of the full variant shows eight 128-bit shared
stores per thread in a six-iteration loop before the dependency
wait. Eight corresponding shared loads per iteration follow the
wait. Across 96 blocks of 64 threads that is 4,718,592 bytes each
way per layer, or 386.9 MB of extra on-chip transfers per step
per GPU. These bytes are separate from external memory bandwidth.
Neither variant spills registers.

### Distinguish early work from its cost

Removing the two existing weight readers slowed the original
implementation by 0.1250 ms per engine step. With both readers,
staging saved 0.0201 ms in the reduction but added 0.0978 ms in
the following interval. Keep both readers, then change the
dependency between the reduction and the output from programmatic
to ordinary completion. This forces each implementation to wait
before starting any of its work. Each early/late pair runs the
same compiled kernel.

| Variant | Engine ms/step | Reduction ms | Projection interval ms | Combined ms |
|---|---:|---:|---:|---:|
| Original early | 35.3326 | 0.7979 | 0.6535 | 1.4514 |
| Original late | 35.4395 | 0.7188 | 0.8511 | 1.5699 |
| Full early | 35.4209 | 0.7713 | 0.7515 | 1.5228 |
| Full late | 35.6157 | 0.7137 | 1.0109 | 1.7246 |

Measured before rounding, staging cost 154.7 µs per step across
these intervals when both started late. Starting early saved
118.5 µs for the original and 201.9 µs for full staging. The
additional 83.4 µs recovered under the reduction left a 71.3 µs
loss. Full staging also lost on whole interior steps in each sweep
and on average for every observed verification width.

### Hold the original instructions fixed

Reserve unused dynamic shared memory on the original binary.
The four ranks reported the same CUDA resource limits. Each GPU
has 48 SMs, so the 96-block grid averages two blocks per SM.
Maximum residency is a capacity bound. The running reduction and
prefetch kernels may also need space.

| Variant | Shared bytes per block | Registers per thread | Max blocks per SM | Reduction ms | Projection interval ms |
|---|---:|---:|---:|---:|---:|
| Original | 128 | 157 | 6 | 0.8264 | 0.6564 |
| Original with half reservation | 24,576 | 157 | 4 | 0.7653 | 0.6778 |
| Original with full reservation | 49,152 | 157 | 2 | 0.7555 | 0.6883 |
| Full staging | 49,152 | 168 | 2 | 0.7674 | 0.7551 |

The full reservation by itself increased the projection interval
by 31.9 µs but shortened the reduction by 70.9 µs. At equal
shared memory capacity, changing the kernel added another 66.8 µs
in the projection interval and 11.9 µs in the reduction. This
control includes changes to scheduling and cache partitioning.
It cannot price the instructions or shared transfers separately.

### Track the last output to finish

Read the GPU global timer at entry, just before the dependency
wait, just after it and after the output store. Record the block
leader's four timestamps after all reads and arithmetic. For each
layer and rank, keep the phases of the **same last finisher**.
Define the handoff as the remaining time to the next gather.
This includes any outstanding warps or stores, timer writes,
grid retirement and gather scheduling. All differences use a
single GPU's clock.

The first probe followed every twelfth block. Its average output
appeared to finish 2.33 µs earlier with full staging. Recording
all 96 blocks revealed that the eight selected blocks accounted
for only 0.59% of the last finishes under full staging. Blocks
72–95 accounted for 96.11%. Ties go to the lowest block index.
Even across all 96 blocks the average leader finished 1.94 µs
earlier. The last one finished 2.52 µs later. This difference
between the average and the last block explains why the earlier
measurements seemed contradictory.

The first full-grid probe had unusually long reductions,
1.357 ms per step for the original versus about 0.8 ms
in the other controls. It showed a 2.59 µs increase in the
projection interval per layer. Use the repeat below for normal
exchange times. Each pair of rows is a separate run. Values
are µs per layer relative to the last local reduction write.
Negative entry means the block began while that reduction ran.

| Last finishing block | Entry | Prepare | Wait | Finish output | Handoff | Next gather |
|---|---:|---:|---:|---:|---:|---:|
| Original | −15.964 | 5.102 | 12.373 | 12.271 | 2.738 | 16.520 |
| Full staging | +1.739 | 8.807 | 0.039 | 5.718 | 2.636 | 18.938 |
| Original | −16.532 | 5.202 | 12.854 | 12.274 | 2.747 | 16.544 |
| Original with full reservation | −4.768 | 2.427 | 4.752 | 12.073 | 2.707 | 17.191 |
| Original | −16.256 | 5.088 | 12.681 | 12.288 | 2.727 | 16.528 |
| Register staging | −15.754 | 17.188 | 2.496 | 4.407 | 2.567 | 10.904 |

The last finisher under full staging reached the work after
the wait 9.07 µs later. Its remaining computation was 6.55 µs
faster and the handoff shortened by 0.10 µs. The net delay was
2.42 µs per layer, or 99.1 µs over 41 layers. The earlier run
without block clocks measured 98.0 µs. The original may have
outstanding loads across the wait. Full staging must consume
them to reconstruct the fragments before the wait.

The last **start** can be a different block. With just the
unused reservation, its mean time moved from −16.52 to +1.94 µs
on unchanged code. The original's lighter preparation let many
of those late starters catch up. With the full reconstruction
the last start averaged +2.28 µs and the last finisher was
ready by reduction completion only 0.61% of the time.

### Keep the head in registers

Keep the first 1,024 expanded columns in registers and store
only the 512-column tail in shared memory. The new implementation
also changes instruction order, unrolling and the sparse escape
scan. It uses 255 registers per thread, 16 KiB of shared memory
per block and no local memory. Both existing readers remain.
All 96 blocks now enter within 0.016 µs on average. Reconstructing
weights early saves 5.62 µs per layer from the end of the
reduction to the next gather.

With block clocks off, the new version won every early-launch
sweep in two boots and each width on average. Across the two
boots the projection interval fell from 0.6540 to 0.4259 and
from 0.6517 to 0.4253 ms per step. The engine step fell from
35.2709 to 35.1302 and from 35.2634 to 35.0709 ms. Some time
shifted into the following gather. Forcing late starts saved
0.1043 and 0.0731 ms on the combined local intervals but gave
mixed results over whole steps.

### Reproduce the output experiments

Use the [same deployment and scalar burst](#running-the-experiments-after-a-scheduling-change)
with a fresh log directory for each world. Run the numerical test first.

```bash
cmake --build build-hy-release --target hy41_staged_test hy41_spec_staged \
    hy41_spec_occupancy hy41_spec_hybrid_pair -j6
build-hy-release/hy41_staged_test
export DGPP_HY41_BURST_STEPS=43
# In each staged or occupancy world
hy41_code_burst 18 1 100 series
# After shutdown, with the cold 100-token control in "$release/free1.json"
python3 tools/hy41/spec_occupancy.py "$occupancy" --reference "$release"
python3 tools/hy41/spec_staged.py "$readers" "$wait" "$registers" --reference "$release"
python3 tools/hy41/spec_staged.py "$clock" "$pad" "$register_clock" \
    --reference "$release" --timeline "$out/timing.html"
```

Leave all staging variables unset for `hy41_spec_occupancy` and
the reader comparison. In each other `hy41_spec_staged` world,
set only the indicated variables to `1` before boot. The clock
mode includes the early and late arms. The interactive report
requires full block coverage. It shows the mean time of the
last finishing block in each layer and the contribution of
each quarter of the grid to the last finishes.

| Control | Environment variables | Source manifest | Executable |
|---|---|---|---|
| Readers | None | `1b3875f9d1dbcd81` | `710273c5bf62bb21` |
| Full early and late | `DGPP_HY41_STAGE_WAIT` | `c94759e568d2500e` | `bc641671d4b744a1` |
| Reservation only | None, occupancy binary | `c94759e568d2500e` | `5ee922130f15bd5c` |
| Register early and late | `DGPP_HY41_STAGE_HYBRID`, `DGPP_HY41_STAGE_WAIT` | `3365c24e8cd5ba17`, `709f1028c457e264` | `eeb055b6a392c472`, `6f4dd3aa58dd40ce` |
| Full clock, initial eight samples | `DGPP_HY41_STAGE_CLOCK` | `c94759e568d2500e` | `bc641671d4b744a1` |
| Full clock, all 96 | `DGPP_HY41_STAGE_CLOCK` | `709f1028c457e264`, `1456b1da68bcbfa2` | `6f4dd3aa58dd40ce`, `83936eb1b03df203` |
| Padded clock | `DGPP_HY41_STAGE_CLOCK`, `DGPP_HY41_STAGE_PAD` | `1456b1da68bcbfa2` | `83936eb1b03df203` |
| Register clock | `DGPP_HY41_STAGE_CLOCK`, `DGPP_HY41_STAGE_HYBRID` | `709f1028c457e264` | `6f4dd3aa58dd40ce` |

These private controls use the same base revision as the complete
position trace. Each executable passed the four-rank hash, zero
swap, cold request and operation stream checks. The current
clock build records all 96 block leaders. The eight-sample figure
documents why the original probe was insufficient.

### Compare the two output kernels across prompts

Run `hy41_spec_hybrid_pair` on the same two sweeps as the
[paired policy test](#alternate-policies-in-a-single-server-process),
with all staging and tracing options unset. This executable
alternates the original and register versions on whole replies,
in ABBA order. Both always use the ordinary score gaps and the
same adaptive policy. All four ranks must agree on the graph,
observed position, advance and arm at every step. Use
`python3 tools/hy41/spec_paths.py "$log" --hybrid` for a strict
comparison.

One of the 61 pairs differed on width. The initial pass of
prose index two used four rows on the original and three on the
candidate. That choice precedes the first output projection.
The initial draft has no shard gaps, so this decision uses the
adaptive scheduler, whose state carries across requests. Every
cursor advance and every subsequent width matched. Use
`--hybrid --inspect-initial` to account for this difference.
It keeps every reply in the engine comparison and excludes
the entire affected pair from attribution. It rejects differences
in advances, later widths, final text or pass counts.

The paired run used manifest `1456b1da68bcbfa2` and executable
`8cb961ed311641da` with four matching streams, zero swap and
uncached prompts. Throughput pools committed tokens over engine
decode time. Cold prefill is the median in seconds.

| Single client | Faster replies | Original → register decode tok/s | Cold prefill s |
|---|---:|---:|---:|
| 64, five classes | 39/40 | 63.897 → 64.291 | 0.18905 → 0.18975 |
| 256, five classes, index zero | 5/5 | 65.242 → 65.623 | 0.20070 → 0.19770 |
| 256, code and JSON | 13/13 | 77.053 → 77.514 | 0.18600 → 0.18530 |
| 512, code | 3/3 | 71.883 → 72.316 | 0.19940 → 0.20040 |
| All pairs, including repeats | 60/61 | 70.080 → 70.503 | 0.19080 → 0.19140 |
| Identical paths only | 59/60 | 70.398 → 70.822 | 0.19110 → 0.19150 |

On the 3,294 matched steps the reduction saved 14.11 µs
and the projection interval saved 232.24 µs. The following
gather cost 25.70 µs more. This predicts 220.65 µs saved
per step against 221.31 µs on the independent engine clock.
The mean projection savings at one, two, three and four rows
were 213.42, 214.59, 244.77 and 235.14 µs respectively.
The full sweep gained 0.60% in decode speed. Resampling
prompt pairs by class and keeping duplicate prompts together
gave a 95% range of +0.55% to +0.66% for this workload.

### Verify the release dispatch

Use the register version for the two packed 768 × 1,536 products
only on captured, single-request TP4 DFly decode at one to four
rows under the light prefetch settings. Keep both side readers.
The row count alone cannot distinguish a single request verifying
three drafts from four requests verifying none. Check the request
count as well. Prefill, eager execution and multi-request graphs
retain the preceding paths.

On the same base revision the release uses manifest
`4f1ecdbdb6860c51` and executable `3359577c7414a07d`.
The 4,680 disassembled instructions in the new kernel matched
the unclocked paired implementation. The projection fixture
checked all four ranks, sparse escapes on both sides of the
1,024-column boundary, raw rows, bitwise output and graph
dispatch. The delayed-input graph test poisons both activation
buffers before an early release. The new path passed at each
eligible width. The ordinary and staged projection fixtures
also passed Compute Sanitizer memcheck.

Compare against the earlier release with the shard policy
(`5f758de426894a4c`, `f993e84d313e54ad`). These are private
checks from separate boots. Use the within-boot paired test
above for attribution. Run four code probes per concurrency
alternating one client with a 100-token limit and eight with a
48-token limit. Then use the mixed chat, code and math control
with two repeats and 32 tokens. All measured requests were
uncached. The two builds matched on responses, decode counts,
proposals and accepts. All ranks passed swap, executable and
operation stream checks.

| Control | Clients | Previous → new decode tok/s | Median cold prefill s |
|---|---:|---:|---:|
| Code | 1 | 65.192 → 65.551 | 0.19890 → 0.20160 |
| Code | 8 | 164.941 → 164.537 | 0.38360 → 0.38885 |
| Mixed | 1 | 71.071 → 71.434 | 0.19640 → 0.19955 |
| Mixed | 4 | 122.799 → 122.712 | 0.28225 → 0.28465 |
| Mixed | 8 | 181.925 → 181.800 | 0.34165 → 0.34390 |

The separate-boot checks show slightly lower rates for the
wider probes and slightly higher median cold prefill times.
No conclusion about statistical significance follows from
one comparison of two boots.

Repeat the [complete-reply counter procedure](#read-volume-over-the-complete-reply)
on `hy41_spec_trace` from the same release manifest. The executable
hash prefix was `5f89000b64a806a0`. Each rank captured 99 graphs
in each boot. The 32 one-request graphs each contained 41 hybrid
projections. The other 67 each contained zero. To verify the
dispatch on a normal trace, add `--check-hybrid` to the
`spec_report.py` command with `--reference`.

The read control is 234 GB/s per GPU. Use 99 committed decode
tokens in 43 steps. Both boots passed the same checks as the
paired experiment, including the speculative path in the
conditioning, unsampled and sampled requests. Each row reports
the mean volume per GPU. Divide the sampled volume by the paired
unsampled decode time for the estimate.

| Counter period | Read misses GB | Sampled ms | Sampled GB/s | Unsampled ms | Estimated GB/s |
|---|---:|---:|---:|---:|---:|
| 20 µs | 295.533 | 1,638.025 | 180.42 | 1,516.550 | 194.87 |
| 10 µs | 294.534 | 1,623.417 | 181.43 | 1,516.742 | 194.19 |

The earlier matched controls used manifest `5b5ecb40ad55a9d0`
and executable `19cc9dde541e2d49`. The unsampled projection
interval fell from 0.654 ms per step in both earlier traces to
0.416 and 0.413 ms. Total read volume changed by less than
0.04% at either period. The estimates reach 83.0–83.3% of the
continuous read control. These L2 read misses exclude writes
and do not measure total DRAM utilization.
