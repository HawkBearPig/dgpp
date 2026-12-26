# An execution budget for single-client Hy4.1 Flash

The full speculative path is the unit of comparison. A useful fast path
has to generate the same tokens in less engine decode time. Increasing
the rate of cache misses by rereading data can make generation slower.

These are private development experiments on the
[TP4 template](../deploy/cluster_hy4.1-flash_bf16_w4.example.json)
with depth-three adaptive DFly. The code prompt produced 99 committed
decode tokens in 43 steps. All four ranks ran the same executable with
zero process swap and matching operation streams. All probes were cold.
The runs used an isolated fabric, one world at a time. The
[release controls](hy41_speculative.md#verify-the-release-dispatch)
give decode rates and cold prefill separately. The replay clocks below
exclude prefill and have no serving throughput interpretation.

## Account for the whole reply

| Per GPU | GB per 43 steps | Mean GB per step |
|---|---:|---:|
| Target fixed matrices including the target output head | 113.923 | 2.649 |
| Selected experts in 41 layers | 156.784 | 3.646 |
| Draft matrices including the correction passes | 21.298 | 0.495 |
| Principal matrix payload | 292.005 | 6.791 |
| Counter estimate of L2 read misses at 10–20 µs resolution | 294.534–295.533 | 6.850–6.873 |

The matrix inventory uses the packed or BF16 operands of the graph
products. For each live step, copy the ordered list of distinct routed
experts before the graph reuses the routing table. Include 2,654,208
bytes per selected expert per GPU. Count the target output head after
exchange 216. At short context the indexed query is inactive. Count
the packed correction down matrix once, the three uses of the cached
vocabulary matrix, and the actual token half of the correction gate
and up rows on the second and third drafts. Include repeated operands
even when they may hit L2. Omit sparse corrections, embeddings, row
descriptors, small ancillary products, activations and writes. The
difference from the hardware counters is a **net** difference. It
cannot establish how many extra bytes any particular reader caused.

The mean duration from the first graph entry through the last exit in
the 10 µs experiment's unsampled partner was 35.273 ms/step. This includes
0.017 ms of gaps. The payload divided by this time gives 192.52 GB/s.
Using the sampled L2 miss volumes with the corresponding paired clocks
gives 194.19–194.87 GB/s. A continuous 234 GB/s read control would take
29.021 ms to transfer the matrix payload of one average step. That
leaves 6.25 ms to account for. The reference measures a specific
streaming kernel. Logical operand rates can exceed it.

### Change the number of read boundaries

After the actual forward pass, read its matrix addresses four times.
Use one 128-thread block per 16 KiB strip and retain a checksum per
warp. Use the same padding for unused route slots and partial strips.
The four schedules traverse strips in the same order. Rotate order
across positions and repetitions. Reject any differing checksums,
routes, row counts, proposals, accepts, cursor paths or replies.

| Where reads stop | Mean launches per step | ms per 43 steps | Matrix GB/s |
|---|---:|---:|---:|
| Nowhere inside the step | 1 | 1,233.81 | 236.67 |
| At layer cadence | 48 | 1,247.13 | 234.14 |
| At each exchange with preceding work | 235 | 1,299.81 | 224.65 |
| At each matrix kernel | 513 | 1,360.91 | 214.57 |

The layer cuts follow the routed accumulation, the target transformer
and draft groups. These passes use host launches and include any
submission delays. They exclude communication and model arithmetic.
Use the graph controls below for a device-scheduled comparison.

## Put real transfers back

The separate network diagnostic captures every local sender and returned
word on the real forward, including the verifier and draft winners. It
runs additional CUDA graphs against private buffers using fresh bus
generations. It lets the engine publish its sampling masks before
waiting for the current forward. For each schedule it runs both a
local graph and the corresponding graph with all 239 exchanges on
the actual four ranks. The local and network readers each use 192
blocks of 128 threads with a grid-stride loop. The comparator checks
each strip against the local reference and every delivered word against
the live result. Each boot verified 657,728 deliveries. All the timing
windows are differences on the same GPU.

| Schedule | What must finish before proceeding |
|---|---|
| Serial | Alternate products and exchanges in the observed order. Omit empty read groups. |
| Gated | Finish the input gather before reading the selected experts. Finish those reads before the latent sum. Allow all other fixed reads in the group to overlap its remaining exchanges. |
| Routed | Wait for each input gather. Allow the latent sum to proceed independently of the expert reads. |
| Independent | Start the two complete chains independently and wait for both at the end. |

All four schedules use **saved senders**. Even the gated schedule
assumes the fixed products can overlap the messages whose contents
they would normally compute. It retains the two stated expert
constraints. It does not implement a forward pass.

The paired boots below use the same binary. Only the replayed
single-run gather block size changes. The wire grid, partition, live
model, 102 reductions and matrix payload stay fixed. The original
forward retains 512 threads for each of its 137 gathers.

| Schedule | Local 512 / 256 ms | With transfers 512 / 256 ms | Matrix GB/s 512 / 256 |
|---|---:|---:|---:|
| Serial | 28.874 / 28.812 | 33.128 / 33.206 | 204.99 / 204.51 |
| Gated | 28.228 / 28.193 | 31.405 / 29.065 | 216.23 / 233.64 |
| Routed | 28.050 / 28.006 | 31.203 / 28.530 | 217.63 / 238.03 |
| Independent | 27.849 / 27.813 | 31.403 / 27.922 | 216.25 / 243.20 |

Each time is a mean per step per GPU over 43 positions, four rotations
and four GPUs. Rates above the continuous read control are possible
with this access pattern. The independent local reader itself processed
the matrix payload in 27.81 ms. These are logical bytes divided by
time, without a DRAM counter measurement on the replay.

The gated schedule accounts for its elapsed time as follows. The reader
interval covers the first through last worker in each group. Bus time
runs from block zero entry through the last block's completion. An
intersection shows concurrent activity, without implying continuous
memory requests throughout either interval.

| Gated replay, ms per step | 512 threads | 256 threads |
|---|---:|---:|
| Inside a reader interval | 28.113 | 28.277 |
| Bus active outside a reader interval | 2.768 | 0.661 |
| Neither | 0.525 | 0.127 |
| Bus active inside a reader interval, already included above | 2.035 | 8.756 |

The bus spent longer in flight with smaller blocks, while much more
of that time coincided with reading. The reader needs 40 registers
per thread. A 512-thread gather at 122 registers per thread plus one
reader block needs 67,584 registers before allocation rounding, more
than the 65,536 on one SM. A 256-thread gather and four reader blocks
need 51,712. The serial control received no such benefit. See also the
[separate admission tests](hy41_projection.md#separate-kernel-admission-from-network-latency)
for the original non-speculative graph. A smaller block alone cannot
create an independent stream of useful work.

### Require each transfer to wait for its own product

The gated replay can send a saved output without first reading the
matrix that produces it. Tighten that assumption for all 239 exchanges.
In a separate boot keep the 256-thread gathers and repeat the serial
and gated schedules as controls. Add two schedules with these rules.

1. Finish all matrices in a work interval before starting the exchange
   that carries its result. Start the next fixed read no earlier than
   the transfer of its own input. Retain the expert input-gather and
   latent-sum dependencies.
2. In the bounded version, allow only the first 18 MiB of scheduling
   slots to run concurrently with the input exchange. Join the transfer
   and this prefix before reading the rest. This tests a timing and
   capacity constraint. The replay still reduces the data to checksums.
   It does not store these operands for a real consumer.

All ranks checked the actual start and stop of every group against
the preceding and following transfers. The bounded plan splits 70
groups. Each 16 KiB scheduling slot counts in full, including the
4,608-byte disjoint row suffixes of the two later draft corrections.
Those two products each occupy 24 MiB of slots for 6.75 MiB of operands.
Use actual loaded bytes in all rates. These schedules model a particular
order of work. They do not establish a hardware upper bound.

| Schedule | Read groups | Local ms | With transfers ms | Bus outside readers ms | Payload GB/s |
|---|---:|---:|---:|---:|---:|
| Serial | 235 | 28.788 | 32.743 | 3.458 | 207.40 |
| Gated | 83 | 28.191 | 28.869 | 0.503 | 235.23 |
| Immediate successor | 235 | 28.825 | 30.320 | 1.225 | 223.97 |
| Immediate successor, 18 MiB | 305 | 29.036 | 30.638 | 1.279 | 221.64 |

The tighter dependencies cost 1.451 ms in this boot. Of that
difference, 0.634 ms is already present in the corresponding local
walks. Adding the 18 MiB limit costs another 0.318 ms, with 0.211 ms
already present locally. The 18 MiB schedule leaves 0.550 ms of
input gather and 0.346 ms of latent reduction outside the reader
envelopes. These two families account for 70% of the exposed
bus time. The first exchange also contributes 0.212 ms. The
separate ranks enter a replay independently, so the first exchange
can include launch skew. The input gather is fully exposed by the
chosen expert release rule. A live route table may be available
earlier and needs its own readiness measurement.

### Locate the difference to live execution

Divide the graph at both ends of all 41 routed intervals. In live
execution these run from the end of the input gather to the start
of the latent sum. In the replay they run from the first expert
reader entry to the last exit. This leaves an opening, 37 ordinary
intervals with five exchanges each, three longer ones with seven,
and the tail containing the final projections, verifier and DFly.
Charge the gaps between graphs separately. All counters below use
the complete positions, including the first and last. The timings
are ms per step per GPU. The two live columns refer to the
**unsampled** requests paired with each counter period.

| Region | GB | Live 10 µs partner | Live 20 µs partner | 18 MiB replay | Difference to first partner |
|---|---:|---:|---:|---:|---:|
| Opening | 0.126 | 0.869 | 0.872 | 0.887 | −0.018 |
| Expert intervals | 3.646 | 16.727 | 16.724 | 15.127 | 1.600 |
| Five exchanges | 2.184 | 12.712 | 12.683 | 10.915 | 1.797 |
| Seven exchanges | 0.197 | 1.422 | 1.433 | 1.033 | 0.389 |
| Tail | 0.638 | 3.527 | 3.543 | 2.677 | 0.850 |
| Gaps | 0 | 0.017 | 0.015 | 0 | 0.017 |
| Total | 6.791 | 35.273 | 35.269 | 30.638 | 4.635 |

The same 37 intervals account for 3.037 and 3.008 ms of the
6.208 and 6.204 ms differences to the earlier gated 256-thread
replay. Enforcing the individual deadlines materially reduces the
apparent opportunity in this region. The comparison charges real
math, routing, cache behavior, scheduling, different launch patterns
and the remaining distributed dependencies together. It does not
assign the whole 4.635 ms to any one mechanism or predict a speedup.

## What would a continuous producer have to do?

The [capacity model](../tools/hy41/spec_flow.py) pairs the address
inventory with the unprofiled 43-step trace on each of four GPUs.
The producer can fetch fixed operands in consumption order into a
store of size B. Each expert list becomes available at the start of
its own work interval. An offline control knows all lists at entry.
Start empty and discard all credit between graphs. For each interval
use the larger of these times.

* A chosen fraction of its measured duration. Apply separate factors
  to work and exchange intervals.
* Time at 234 GB/s to supply the still missing operands due in this
  interval after consuming previously stored bytes.

Spend remaining capacity on the next known operands, limited by the
store and the remaining work of this step. The simulator checks that
elapsed time equals both the sum of floors and overruns and the time
for payload plus unused service. It also checks an independent
cumulative-demand calculation for the unlimited offline case.

The assumptions favor the producer. Accesses have no granularity,
storage has no overhead and the exchange interval can coexist with
full-rate reads. Both measured interval kinds already overlap useful
work. The fractions below are sensitivity tests, without claiming
these speedups are feasible.

| Work floor | Exchange floor | 18 MiB, ms per step | Extra ms above 29.021 | Savings with all expert lists known, ms | Savings with unlimited space, ms |
|---:|---:|---:|---:|---:|---:|
| 90% | 100% | 32.934 | 3.914 | 0.727 | 0.002 |
| 80% | 100% | 31.516 | 2.495 | 1.533 | 0.077 |
| 80% | 50% | 29.449 | 0.429 | 0.146 | 0.255 |
| 0% | 100% | 29.149 | 0.129 | 0.035 | 0.120 |

The last two columns change one assumption at a time and overlap.
The 80% work case with full exchange durations exposes 2.285 ms in
the expert intervals alone. Increasing storage helps little there.
The last row is the optimistic read-only case. The gated replay
independently tests an optimistic schedule on the hardware. It
uses different grouped launches and has no storage cap.

Running the same calculation on the other unprofiled boot gave
2.472 and 0.433 ms above the payload budget at an 80% work floor
with full and half exchange floors, respectively.

## Check an early read in the live graph

The calendar experiment advances the first 1 MiB of 175 reader groups
by one group. The 41 transitions across an expert scan are included.
The number of requested bytes is fixed. Each group gives up exactly
the prefix that the preceding group reads. Keep the interleaved input
layout and the separate query, KV and routing paths. In the protection
arms, request persisting priority only for the scheduled prefix. All
arms share the same context limit. CUDA returned 4.5 MiB for a 4 MiB
request. Check the policy recorded on every modified kernel.

The first two replies condition the scheduler. The next 16 rotate
four arms in orders 0132, 1203, 2310, 3021. A second timing boot
replaces the current-position protection arm with the new address
loop at the **original** locations. The third boot repeats the first
schedule with paired clock calibration trains and 20 µs read-miss
counters on all four ranks. Compare the same 40 interior positions
per sweep. The engine timings in the report include both edges.

| Live reader | First boot, ms/step | Loop control boot, ms/step | Extra L2 read misses in counter boot, MB/step |
|---|---:|---:|---:|
| Original | 35.188 | 35.217 | 0 |
| Original with protection | 35.310 | | +23.61 |
| New loop at original locations | | 35.163 | |
| Early | 35.560 | 35.571 | +120.61 |
| Early with protection | 35.414 | 35.386 | +31.22 |

The new loop at the original locations saved 0.054 ms. Moving
183.50 MB earlier added 0.408 ms compared with that control.
Protection recovered 89.40 MB of the additional read misses and
0.146 ms in the first timing boot. The counters cover every reader.
They cannot distinguish a second load of a moved line from eviction
of another line. At 234 GB/s the 120.61 MB increase corresponds to
0.515 ms of serial read service. It would be incorrect to subtract
that directly from a graph with overlapping work.

A useful successor has to show when reads ran relative to their
consumers, preserve the overall read budget, and shorten the live
decode. The observed loss rules out this specific unconditional
shift as a default.

## Issue the reads during inference

The live producer changes the schedule of all 1,208,442,880 bytes
on the serial side stream. It replaces 300 launches at three and four
target rows or 382 at one and two rows. Leave the other independent
readers and the expert address paths in place. Every graph still runs
all model kernels, sampling, rejection and drafting. Before removing
the side stream, check that its inputs still reach both joins through
surviving graph paths. The verifier and the next draft both depend
on this check.

The producer uses 16 blocks of 256 threads. The first block of each
bus kernel increments a device counter at entry. A window becomes
eligible at a specified count. No consumer spins waiting for the
reader. All 16 blocks record the start and finish of every group.
Validate those intervals against the corresponding bus timestamps
and require all 239 entries and completions. End each step with a
join. The reader has a bounded wait and an incomplete schedule
invalidates the comparison.

### Validate the release point

The first schedule triggered reads at the exchange following the
old fork. This released attention's output matrix **after** the
product that needed it. The feed-forward input weights, issued on
the same exchange, were used afterward. The correction matches
every base address and byte extent to the first product following
the original fork. In particular the target and draft share an
output head. Assigning both references to the first use in the
graph fails the ordering check.

Change just the 47 output groups that missed their product, one
per target and draft attention layer. This advances 394.265 MB by
one exchange. Keep the other 129 groups unchanged. Use the same
18-reply rotation as for the calendar. Positive time differences
below mean the intervention cost time. Compare each intervention
to its own original arm in the same boot.

| Release rule | Original interior ms/step | Smaller gathers | Producer | Both | Change in expert intervals with producer |
|---|---:|---:|---:|---:|---:|
| Fork | 35.232 | −0.029 | +1.202 | +1.236 | +0.372 |
| First use | 35.248 | +0.002 | +0.580 | +0.670 | +0.377 |

All corrected windows started before the end of the interval
containing their first product. Only 754.76 MB per step in whole
groups completed before that deadline. For 455.17 MB triggered
on the output gathers, just 0.33% completed by the next exchange
entry. These are group envelopes. Some initial cache lines may be
useful even when the last worker is late.

In a separate matched counter boot, the corrected producer added
39.16 MB of L2 read misses per interior step. Smaller gathers
alone removed 1.13 MB. The combination added 49.47 MB. In the
unprofiled timing boot the smaller gathers alone moved 0.72 ms
from sliding attention into the preceding low-dimensional gather.
The end-to-end effect was close to zero. The register conflict in
the sustained read replay does not by itself explain the live
execution time.

### Separate resource use from the reads themselves

Use the original 512-thread gathers throughout this experiment. A new
idle arm keeps **all** original readers and launches the same 16-block
grid on the side. It waits on the same progress counter, walks the
schedule and records timestamps with its matrix loads disabled. This
measures the combined cost of residency, polling, launches and timing.
It does not distinguish those costs from one another.

The segmented arm starts the first grid at the first captured fork
and one grid at each of the 41 ordered expert accumulations. Each grid
exits after the last fixed group preceding the next expert scan.
The grid spans 42 sections in total. The producer and segmented arms
use exactly the same byte ranges and release counts. The grouping and
launch stream differ. The diagnostic computes the overlap of each
section's first and last read with every live expert interval.

| First-use release | Engine ms/step | Interior ms/step | Expert interval change, ms | Expert ms inside reader envelopes |
|---|---:|---:|---:|---:|
| Original | 35.192 | 35.287 | 0 | |
| Original plus idle reader | 35.626 | 35.701 | +0.334 | 17.094 |
| Single producer | 35.694 | 35.782 | +0.359 | 17.119 |
| 42 sections | 35.391 | 35.462 | +0.092 | 0.000 |

The segmented reader saved 0.320 ms versus the continuous one. It
won 151 of 160 matched interior positions. The apparent expert
regression was largely reproducible with the matrix loads disabled.
The remaining 0.092 ms difference illustrates why the envelope
check alone cannot prove complete isolation.

Next release the 37 late output-gather groups on their preceding
latent sum. These groups total 455.172 MB. Require both groups in
each pair to fit within 18 MiB combined. This bounds the scheduled
payload, without guaranteeing cache residency. The change applies
to both active producer schedules. It never moves reads across a
selected-expert scan. Repeat both resident controls. This is a
separate boot with the same executable and confirmation of the
same schedule sizes and target and draft paths.

| Earlier release | Engine ms/step | Interior ms/step | Expert interval change, ms | Expert ms inside reader envelopes |
|---|---:|---:|---:|---:|
| Original | 35.221 | 35.310 | 0 | |
| Original plus idle reader | 35.658 | 35.735 | +0.346 | 17.094 |
| Single producer | 35.590 | 35.662 | +0.374 | 17.122 |
| 42 sections | 35.233 | 35.324 | +0.099 | 0.000 |

Moving the groups raised the whole-group volume completed by
the end of the first product interval from 754.82 to 778.20 MB
for the segmented reader. The rest of the apparent gain cannot
be attributed solely to that change in a separate boot. Against
the original, two sweeps won and two lost. The segmented reader
lost 0.014 ms on average and won only 46 of the 160 positions.
Keep this implementation in the diagnostic binary.

In the matched counter boot the idle arm added just 2.36 MB of
L2 read misses per step to 6,876.76 MB in the original. The single
producer added 58.13 MB and the segmented one 57.12 MB. Use the
unprofiled runs for timings. In the profiled segmented run 941.04 MB
of whole groups finished within their first product interval, versus
778.20 MB without sampling. Sampling itself changed the schedule.

## Design the next execution around the full step

Treat a standard interval between expert scans as one unit with
five outgoing results. It starts at the latent reduction and
covers the paired output projection, output gather, next low
projections, low gather, attention, attention reduction, FFN
input and routing, and input gather. The next selected expert
list ends the unit. Keep the three longer Engram intervals and
the verifier and draft tail as separate schedules.

* Give the producer a finite lifetime. The 42-section run demonstrates
  how to give back resources at each expert boundary. Hold only the
  tiles needed for the nearest computation. A design with a separate
  reader also has to pay for the consumer loading those bytes again.
* For a computation-bearing version, assign the packed weight tile
  and its matrix product to the same worker. Load the tile into
  registers while the corresponding activation is in flight. Start
  its product when the input is valid. Preserve the existing dot
  product order, sparse corrections, BF16 boundaries and reduction
  order. Release the worker as soon as it hands off the last tile.
  Use the live route table before issuing any dynamic address.
* Admit the transfer alongside the workers. Check actual register
  counts and shared memory for **both** kernels. Enforce per-tile
  input readiness and all-contributor readiness before publishing a
  result. The saved-message replay demonstrates the importance of
  both constraints. It cannot check numerical correctness of a new
  overlap scheme.
* Compare a real implementation with the original in the same
  rotation. Require bitwise fixtures, unchanged routed selections
  and proposal path, and a complete engine gain at one client.
  Recheck other widths and prefill before changing dispatch. Track
  payload per committed token separately from all measured misses.
  A higher miss rate alone earns no throughput credit.

The bounded replay still costs 1.62 ms more than continuous reads
before doing the math. Reaching the original read target under
that particular schedule would require changing its serial work
as well as closing the live-to-replay gap. No production change
was made on the strength of this replay.

The [five-exchange prototype](hy41_interval.md) implements this
comparison in the live graph. It includes the paired timing controls,
per-rank numerical checks, a counter run and a second replay that
substitutes the six packed products inside the model graph.
The [distributed delay experiments](hy41_critical.md) measure how
much of a delayed transfer reaches the entire step and test an
expert pipeline in the native scalar graph.

## Reproduce the diagnostics

Use the [scalar timing procedure](hy41_speculative.md#running-the-experiments-after-a-scheduling-change)
and the release code control in `free1.json`. Match a
[calibrated counter boot](hy41_speculative.md#read-volume-over-the-complete-reply)
to that control. Set `DGPP_HY41_BURST_STEPS=43` for these traces.
Leave `DGPP_HY41_TRACE_STEPS` unset except when collecting counters.
The probes are opt-in build targets. Use each as the server executable
on all four ranks in a separate boot. Record a hash of the build inputs
and the executable and verify all deployed process hashes and zero swap
before and after each run. Never run another world or build during the
measurement.

```bash
cmake --build "$build" --target hy41_spec_stream hy41_spec_wire \
  hy41_spec_calendar hy41_spec_wave hy41_spec_trace -j6

# Once per diagnostic world. Use five or eighteen as specified below.
python3 scripts/timed_load.py "$host" "$port" --concurrency 1 --classes code \
  --max-tokens 100 --warm 0 --repeat "$repeats" --json-out "$world/series.json"
```

* `hy41_spec_stream` uses five replies, one conditioning and four
  measured. Use the same five for each `hy41_spec_wire` boot. Set
  `DGPP_HY41_WIRE_THREADS` to 512 or 256. The read grid defaults to
  192 blocks. Set `DGPP_HY41_WIRE_DEADLINES=1` for the immediate
  successor and 18 MiB controls. The wire probe wraps the host
  arm and finish calls as well as graph launch. Use only this
  single-client, fixed-length workload with it.
* `hy41_spec_calendar` uses 18 replies. Run the default and then
  set `DGPP_HY41_CALENDAR_CONTROL=1` in a separate boot.
* `hy41_spec_wave` uses 18 replies. Leave all wave variables
  unset for the initial schedule. Set `DGPP_HY41_WAVE_BY_USE=1`
  for first-use release. Adding `DGPP_HY41_WAVE_SEGMENTS=1`
  replaces the small-gather comparisons with the idle and
  segmented controls. Add `DGPP_HY41_WAVE_ADVANCE=1` to that
  combination to advance the 37 groups. Unset these flags to
  disable them.
* For the calendar or producer counter runs, set
  `DGPP_HY41_TRACE_STEPS=43` at startup and sample the L2
  read-miss counter on every rank across all 18 replies. Pass
  `--counters` and the four sample files in rank order to the
  matching analysis command. Check operation streams on shutdown.

Run the reports offline. Each log directory includes the rank logs
and the four binary operation streams. The reports check the live
responses against the release reference. No replay elapsed time
contributes to a serving benchmark.

```bash
python3 tools/hy41/spec_stream.py "$stream" --reference "$release" \
  --paired "$trace" --stream-gbps 234
python3 tools/hy41/spec_wire.py "$wide" "$compact" "$deadlines" \
  --reference "$release" --paired "$trace"
python3 tools/hy41/spec_flow.py "$stream" --reference "$release" \
  --paired "$trace" --stream-gbps 234
python3 tools/hy41/spec_calendar.py "$calendar" --reference "$release"
python3 tools/hy41/spec_wave.py "$wave" --reference "$release"
python3 -B -m unittest discover -s tools/hy41
```

### Build identities

Base revision `a629f38ec83f09f49ba81f27b8e03bfd8fb46b9e` plus local
changes. Both columns give SHA-256 prefixes. The manifest hashes
source, build definitions, templates, tests and diagnostic tools.

| Control | Source manifest | Executable |
|---|---|---|
| Release | `4f1ecdbdb6860c51` | `3359577c7414a07d` |
| Matched trace | `4f1ecdbdb6860c51` | `5f89000b64a806a0` |
| Matrix walk | `1cbfba20c3f5d2f2` | `37faacdc01625aca` |
| Prefix timing and counters | `eded5fca92c8369d` | `b4f6a533c46d8496` |
| Network replay, both gather sizes | `6e32e31c914d0d85` | `04a42ced82fc652a` |
| Live fork release | `ee52689055b3c989` | `17bc546a1dff7044` |
| First-use timing and counters | `d244c9f58554597d` | `f4dd303497fada90` |
| Idle and segmented controls | `a86b7fbd725e4875` | `69c97dfbeb3f91cb` |
| Transfer deadlines | `89a0abd96b8330ce` | `9c5879cd0bcfa8b2` |
