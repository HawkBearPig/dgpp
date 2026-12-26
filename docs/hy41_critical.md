# Which dependencies cost time in Hy4.1 Flash?

Starting the down projection early for the first four expert tiles
saved [0.286 ms per speculative step](#verify-the-native-schedule)
in a paired comparison. The native path reached an estimated
195.12–195.42 GB/s per GPU on the code reply. The largest remaining
difference from the read reference lies in the
[intervals between experts](#what-remains-across-the-complete-step).
They include both computation and communication.

These are diagnostic controls on four GB10 GPUs. All timings here use
one client with adaptive depth-three DFly unless stated otherwise.
Each cold 100-token code reply has 99 committed decode tokens in 43
steps. Compare a complete step, including verification and the draft
for the next step. The [execution budget](hy41_execution.md) measured
6.791 GB of principal matrix operands per GPU per step and a continuous
read reference of 234 GB/s. The two numbers imply a reference time
of 29.02 ms. They do not establish an attainable inference speed.

## How to tell if a rank is holding up the other three

Interpose on the live graph. Keep all 239 transfers, every product,
every reader and the original dependencies. Record block zero's entry,
the final block to stage its data, and the last completion for each
transfer. In a separate run insert a delay after the sender and before
the transfer. Rotate the selected sender by site and step. Alternate
6 and 24 µs every four steps at each site. Include all 41 expert
reductions, the verifier, five low gathers in the draft and the three
correction gathers. Each step has 25 doses of each size.

Use four schedules in balanced order across complete cold replies.
The unmodified control cost 34.998 ms per engine step. Adding 50
empty nodes cost 0.135 ms. Use the empty nodes as the control for
the doses.

For a sender and receiver, estimate a lower envelope of receiver
completion minus sender staging on the other 189 transfers within
one empty-node control launch. Preserve the direction of each path.
The difference contains the unknown clock offset. Adding it to
the sender's staging time puts the estimate on the receiver's
clock. The constant offset cancels. Recompute each receiver's latest
path after adding the prescribed delay. Pass the change to the next
exchange, continuing to the end of the graph. The estimator holds
local compute time and the residual completion time fixed. It
assumes negligible clock drift over one graph. A staging clock
precedes posting and a completion clock includes local work, so
the envelope cannot measure the link alone.

| Dose placement | Predicted extra ms/step | Measured extra ms/step |
|---|---:|---:|
| Rotating one GPU | 0.595 | 0.354 |
| All four GPUs | 0.750 | 0.509 |
| Difference | 0.155 | 0.155 |

The rank contrast worked on this workload. Both absolute predictions
overestimated cost by 0.241 ms. A model which simply adds the duration
of every late sender would miss both the rank contrast and the effect
of concurrent work.

## Account for the common error

Apply the same dose to all ranks. Either hold back only the exchange
or hold back its sibling too. The sibling is an immutable-weight
reader at the 41 expert sums and an attention gate at the five draft
gathers. Give each graph its own zero-duration control. Leave the
remaining four doses unchanged as checks. The local window runs
from the previous exchange finishing until the next one finishes.

| Region | Dose µs | Exchange only, µs | Both branches, µs |
|---|---:|---:|---:|
| Expert sum | 6 | 2.99 | 5.63 |
| Expert sum | 24 | 17.36 | 23.80 |
| Draft gather | 6 | −0.05 | 5.90 |
| Draft gather | 24 | 4.02 | 24.35 |
| Four checks | 6 | 5.65 | 5.83 |
| Four checks | 24 | 23.33 | 23.03 |

The first boot had large excursions. Holding both branches added
0.33 to 2.24 ms by sweep. Its 1.240 ms mean was inconclusive. In
the repeat, holding only the exchange added 0.464 ms and holding
both added 0.717 ms. The 0.253 ms difference accounts for most of
the common error. At the expert sums a 24 µs delay gave the reader
time to run. Staging shortened by 1.15 µs, the rest of the exchange
by 3.23 µs, the output product by 1.59 µs and the next gather by
0.59 µs. In the draft, exchange entry moved by only 7.79 µs and
staging shortened by 3.86 µs. Holding the gate back moved entry by
23.99 µs. This controlled difference identifies the effect of the
sibling. It does not distinguish every hardware resource it used.

### Try earlier admission on the real graph

Allow the transfer to launch when all blocks of the low projection
have launched. Keep the dependency wait before accessing the data.
Test the 42 target projections, five draft projections, and both.
Compare the four delivered quarters after the gather to avoid
introducing a send-side barrier. All 115,488,000 tested 16-bit
words and all expert lists matched.

| Earlier launch | Target through reduction, ms | Draft through reduction, ms | Whole engine ms/step |
|---|---:|---:|---:|
| Neither | 10.271 | 0.926 | 35.109 |
| Target only | 10.267 | 0.923 | 35.101 |
| Draft only | 10.285 | 0.933 | 35.154 |
| Both | 10.276 | 0.933 | 35.141 |

On the target, the low projection and transfer saved 0.117 ms.
Attention and the subsequent reduction took 0.113 ms longer.
The full-step effect varied in sign. Keep the original transfer
schedule.

## Find the expensive part of an expert transition

Use a separate build of the expert kernels to stamp a CTA leader at
entry and just after its dependency wait. Stamp the finish after the
last writing warp in the block. After the graph, collapse the 24
gate/up blocks and 48 down blocks per expert separately. Check every
ordered tile ID against the [wire replay](hy41_execution.md).
Use separate arms for reader clocks, product clocks and both.
In a single unprofiled rotation the original cost 35.000 ms per
step, product clocks 35.033 and both 35.021.

The product-only clocks gave these means per routed layer across
four ranks, 41 layers and 43 steps.

| Segment | µs |
|---|---:|
| Input gather completion to first gate ready | 4.16 |
| First gate ready to last gate finish | 252.43 |
| Last gate finish to first down ready | 1.12 |
| First down ready to last down finish | 145.11 |
| Finish to latent sum entry | 4.97 |

The first expert's activation finished 226.95 µs before the last
one. About 41% of experts were ready halfway through gate/up.
The final gate tile began 28.91 µs before the last gate block
finished. These are opportunities to issue work. There is no basis
for charging 227 µs of idle memory time.

### Measure the available bandwidth during that interval

Repeat with pulse-aligned 10 µs L2 read-miss counters on every GPU.
The sampled rotation cost 37.84–38.15 ms per engine step, so use
the separate unprofiled rotations for timing decisions. The counter
estimates are for all reads in each window. They include overlap
with the reader and do not measure transactions at the DRAM pins.
Use 40 interior steps per reply.

| Window | Product clocks, ms/step | L2 read-miss GB/s | With both clocks, GB/s |
|---|---:|---:|---:|
| Input delivery through 20 µs after gate ready | 0.997 | 184.40 | 180.79 |
| Gate body | 9.136 | 231.39 | 231.05 |
| Last 15 µs of gate through first 15 µs of down | 1.279 | 126.07 | 126.08 |
| Down body | 4.869 | 213.17 | 213.46 |
| Last 15 µs of down through latent sum entry | 0.830 | 145.11 | 151.54 |

Shifting the endpoints together by ±5 µs left the handoff between
126.07 and 130.89 GB/s in the product-only arm. The end window was
much less certain at 113.15 to 183.77. At a 234 GB/s reference, the
handoff deficit in the sampled graph was about 0.59 ms per step.
This estimate holds the observed bytes fixed. It cannot predict
the cost of changing their order.

## Test the dependency directly

Split the last four active gate tiles and the first eight down tiles
from the rest. At least 16 distinct experts are active in every
measured layer. The two pieces use disjoint activations. Compare a
serialized split, two independent branches and a joint grid for the
pieces. Keep the same accumulation and the next two exchanges.
Each schedule ran in the original speculative graph for four full
sweeps after two conditioning replies.

| Execution | Experts, ms/step | Through next output gather | Engine ms/step |
|---|---:|---:|---:|
| Original | 16.733 | 18.535 | 35.114 |
| Serialized pieces | 17.580 | 19.403 | 35.977 |
| Independent branches | 17.087 | 18.895 | 35.466 |
| Joint grid | 17.071 | 18.889 | 35.458 |

The joint grid recovered 0.519 ms from the serialized pieces.
The extra boundaries had cost 0.863 ms. The comparison against
the split control justified a second implementation.

### Use the original two launches

Let the first grid do all the gate work and attempt some down
work too. Publish each gate block only after all its activation
stores. The 24 publishers form an acquire-release chain per
expert. A down block that acquires 24 can use that activation.
Otherwise leave its work for the second launch. Never spin waiting
for another block. The second grid checks the decision after its
ordinary dependency wait. Each element has one writer. Expert
ordering, the floating-point operations and accumulation are
unchanged.

Compare four arms. The forced fallback exercises the same first-four
work distribution but rejects every early claim. The all-expert arm
starts with eight gate tiles, then interleaves gates with down work
for the expert eight tiles earlier. Record tried and deferred block
counts for every layer. Validate each reorganization in a separate
boot against all 41 local latent contributions and deliveries. Both
the split and progressive experiments compared 188,928,000 16-bit
words each with zero differences. All routes matched the wire walk.

| Execution | First engine ms/step | Repeat | First expert ms/step | Repeat |
|---|---:|---:|---:|---:|
| Original | 35.083 | 35.162 | 16.725 | 16.765 |
| Forced fallback | 35.146 | 35.181 | 16.746 | 16.773 |
| First four | 34.881 | 34.937 | 16.477 | 16.511 |
| All experts | 34.954 | 34.956 | 16.535 | 16.554 |

First four won all eight paired engine sweeps. The mean savings
were 0.251 ms inside the expert intervals and 0.214 ms across the
step. Both timing boots issued all 5,415,936 attempted blocks early
on this path. The wider pipeline deferred 988,012 and 998,546 of
45,365,760 attempts. For four rows, the mixed grid used 168 registers
per thread versus 98 in the dedicated down grid. Moving all down
work to the larger kernel changes the resources available to it.

The native dispatch uses the first four tiles only for captured TP4
single-request DFly in the light-reader configuration, at most four
target rows, top 16 and packed 1536 × 384 experts. Unpack clears
four readiness counters in the request workspace. All active
decisions are overwritten on each launch. Missing tiles, including
an entirely padded grid, perform no arithmetic. The original two
grids remain available for wider workloads and for replays that
depend on their argument layouts.

## Verify the native schedule

Count the actual early and fallback grids on every rank. The 32
one-request graphs must each have 41 pairs, and the 67 wider graphs
must have none. Check the four active scalar shapes independently.
A first comparison selected the serial path on both sides. The
workspace allocator had used its maximum token capacity to decide
whether to reserve the handoff, so a four-row request had no
handoff. Discard those timings. The workspace now reserves 208 bytes
before alignment. The live request determines whether to use it.

Validate the control as well. In a small captured graph, replacing
an eleven-argument gate with a nine-argument gate using its own
borrowed argument storage zeroed the first seven inputs. Compute
Sanitizer reported a null read in the serial gate. The diagnostic
now takes arguments from the untouched graph, changes only the
clone and checks every argument byte against the source before
instantiating it. The corrected fixture passed memcheck at one
through four rows. This graph surgery occurs only in the diagnostic.

Use a new boot to compare the local and delivered values at all 41
sums over the four-arm rotation. All 188,928,000 checked 16-bit
words matched the serial control. The ordered route lists matched
the independent wire recording. Remove the observers and compare
eight adjacent pairs, four in each order. Both arms use the same
workspace and counter reset. The unit is ms per speculative step.

| Schedule | Experts | Through output gather | Full GPU burst per step | Engine |
|---|---:|---:|---:|---:|
| Serial | 16.752 | 18.563 | 35.191 | 35.115 |
| Native | 16.473 | 18.282 | 34.906 | 34.828 |
| Saved | 0.279 | 0.281 | 0.286 | 0.286 |

The complete engine gain was 0.82%. All eight pairs favored
the native schedule. The savings ranged from 0.184 to 0.474 ms
with a median of 0.266 ms. The surrounding work left the local
gain intact. The two clocks have different endpoints. Use the
engine clock for decode tokens per second and the GPU burst for
the bandwidth calculation.

### Check normal executables on more prompts

Build `dgpp_serve_app` and `hy41_serial_control`. The control links
the private serial forward object into the ordinary serving executable.
Leave all diagnostic environment variables unset. Use an isolated
fresh boot for each executable with no graph wrappers. Repeat the
100-token code request eight times. Then run two 48-token code
probes each at four and eight clients, followed by the 45
single-client cases from the
[prompt sweep](hy41_speculative.md#compare-the-two-output-kernels-across-prompts).
Run code, prose, chat, math and JSON in that order at each of indices
0, 12, 13, 1, 2, 14, 15 and 3 with a 64-token limit. Finish with
index 0 in all five classes at 256 tokens.

The two boots matched on every response, decode length, row and
step count, proposal and acceptance count. All requests were cold.

Throughput uses committed decode tokens divided by total engine
decode step time. The last two columns give median cold prefill
seconds per probe. The different boots are a check on the paired
measurement. Small differences on the unchanged wider path do
not establish a gain.

| Workload | Clients | Serial tok/s | Native tok/s | Serial prefill s | Native prefill s |
|---|---:|---:|---:|---:|---:|
| Code | 1 | 65.59 | 66.18 | 0.1998 | 0.1999 |
| Mixed | 1 | 64.65 | 65.13 | 0.1915 | 0.1904 |
| Code | 4 | 125.95 | 126.02 | 0.2935 | 0.2915 |
| Code | 8 | 185.41 | 185.67 | 0.4020 | 0.4004 |

The scalar code runs each committed 792 tokens in 344 steps across
eight replies. All eight favored the native build. In the mixed
sweep the native build won 43 of 45 cases. Across 3,795 committed
tokens and 1,657 steps the average fell from 35.425 to 35.165 ms.
The step-weighted savings were 0.284 ms on code, 0.258 on prose,
0.287 on chat, 0.277 on math and 0.170 on JSON.

## What remains across the complete step?

Pair each sampled reply with the same unsampled path in its boot.
Check all 43 cursor transitions, proposal counts, acceptances,
widths and message sizes against the wire recording. Divide the
mean L2 read miss volume per GPU by the unsampled GPU time for the
estimate. The measured counter rate includes the cost of sampling.
The matrix rate instead uses the 292.005 GB operand inventory. These
rates omit writes. None measures total physical DRAM utilization.

| Period | Read misses GB | Sampled ms | Sampled GB/s | Unsampled ms | Estimated GB/s | Matrix GB/s |
|---|---:|---:|---:|---:|---:|---:|
| 10 µs | 294.542 | 1,612.111 | 182.71 | 1,507.226 | 195.42 | 193.74 |
| 20 µs | 295.578 | 1,636.120 | 180.66 | 1,514.827 | 195.12 | 192.76 |

The estimated rate reached **83.4–83.5%** of the 234 GB/s reference.
The earlier traces with serial experts measured 194.19 and 194.87 GB/s.
Read volume at the same period changed by less than 0.02%. Elapsed
time varies across boots. For instance, the interior 40 steps of the
20 µs unsampled partner saved 0.197 ms per step in experts and spent
0.126 ms more in target exchanges. At 10 µs the corresponding changes
were 0.253 ms saved in experts and 0.102 ms saved in exchanges. In the
same-process experiment all eight expert savings fell between 0.258
and 0.322 ms. Exchange savings ranged from −0.075 to +0.129 ms and
averaged +0.012 ms. Those results do not establish a transfer penalty.

Group each complete interval between experts, including all exchanges
and adjacent products. This keeps overlapping traffic together. Split
the tail at the verifier and at the first correction gather. Keep every
step, including the endpoints and all 42 gaps between steps. The gap
column subtracts each region's estimated time at 234 GB/s from its
unsampled time. Each row uses the L2 misses measured within those
boundaries. These values estimate where the difference occurs. The
amount recoverable by changing a dependency must be tested separately.

| Region | 10 µs partner ms | Gap ms | 20 µs partner ms | Gap ms |
|---|---:|---:|---:|---:|
| Opening | 0.876 | 0.320 | 0.880 | 0.321 |
| Experts | 16.476 | 1.059 | 16.526 | 1.095 |
| 28 five-exchange sliding-attention intervals | 10.299 | 2.155 | 10.370 | 2.170 |
| 9 five-exchange indexed-attention intervals | 2.399 | 0.768 | 2.413 | 0.769 |
| 3 seven-exchange intervals | 1.440 | 0.552 | 1.453 | 0.558 |
| Last target projections through verifier | 0.688 | 0.072 | 0.688 | 0.068 |
| Draft through vocabulary head | 2.578 | 0.597 | 2.592 | 0.604 |
| Corrections and publication | 0.279 | 0.241 | 0.290 | 0.250 |
| Gaps | 0.016 | 0.016 | 0.017 | 0.017 |
| Total | 35.052 | 5.779 | 35.229 | 5.853 |

Work **between** expert intervals accounts for 3.475–3.497 ms,
about 60% of the remaining difference. Moving every internal
counter boundary by ±5 µs while fixing both endpoints keeps the
combined gap between 3.42 and 3.50 ms. Even removing this entire
difference with unchanged traffic elsewhere would yield about
217 GB/s. The expert intervals themselves account for about 19%.
The clock gaps between graphs account for less than 0.4%.
The [five-exchange investigation](hy41_issue.md) splits the 28 ordinary
sliding intervals, measures the native readers and tests early delivery
while the GPUs still send and verify their actual contributions.

## Price the order of reads and transfers

Run [the recorded-transfer control](hy41_execution.md#put-real-transfers-back)
on the same positions and ordered routes. The GPU reads the same matrix
addresses, produces checksums and sends the previously recorded values.
It compares each delivery with the corresponding live result. A replay
can overlap reads with the transfers that need their results because it
already knows the senders. It cannot measure inference throughput.

The 28 sliding-attention intervals take 10.299–10.370 ms per step in
live execution. The replay with 256-thread gathers, one-product
lookahead and 18 MiB of scheduling slots takes 9.015 ms. The difference
of 1.284–1.355 ms includes live computation, dependencies, ancillary
traffic and changes in resource use. Changing just the replay's gather
size to 512 threads gives 8.970 ms. The 256-thread version without the
storage cap takes 8.792 ms. Grouping each fixed-weight interval into one
read while keeping both expert waits gives 7.798 ms. The matrix inventory
of those intervals divided by 234 GB/s gives 7.804 ms.

The 1.217 ms spread between grouped and bounded reads combines several
changes. To isolate them, create two ordered chains of GPU launches.
One reads weight strips and the other transfers data between GPUs.
In all four schedules each of the 41 expert reads must start after its
own input gather completes and finish before the corresponding latent
sum starts. Keep all 239 messages, the verifier and the next draft.

| Schedule | Change from the preceding schedule |
|---|---|
| Gated | One fixed read between successive experts. The 42 fixed groups and 41 expert groups use 83 launches. |
| Divided | Split the fixed groups at product boundaries. Keep the same waits between chains. The resulting 235 launches remain in the next two schedules. |
| Outgoing | Hold each outgoing transfer until its matrix group has finished reading. The reader can continue to the next fixed group. |
| Next | Allow only the immediate fixed product to read while its input arrives. There is no capacity limit within that product. |

Verify the graph layout, the start and end of each group relative to its
required messages, every checksum and every recorded delivery. Rotate
all four schedules at each position across four replies after conditioning.
Also replay each read schedule locally with the transfer chain omitted.
The final three local graphs have the same work and dependencies.

Both boots checked 657,728 deliveries. The tables give mean ms per step
per GPU. The 512-thread gather matches the live kernel's block size.
The 256-thread gather is a separate replay control. Neither changes the
real forward that produces the recording.

| Gather threads | Scope | Gated | Divided | Outgoing | Next |
|---:|---|---:|---:|---:|---:|
| 256 | Local reads alone | 28.149 | 28.782 | 28.747 | 28.758 |
| 256 | All reads and transfers | 28.903 | 29.376 | 29.939 | 30.320 |
| 256 | 28 sliding intervals | 7.782 | 8.182 | 8.591 | 8.788 |
| 512 | Local reads alone | 28.215 | 28.828 | 28.801 | 28.807 |
| 512 | All reads and transfers | 31.224 | 29.654 | 30.128 | 30.383 |
| 512 | 28 sliding intervals | 9.217 | 8.258 | 8.636 | 8.805 |

Splitting the reads cost 0.61–0.63 ms locally. With real transfers
it cost 0.473 ms at 256 threads but **saved 1.570 ms at 512 threads**.
Every rotation in each boot agreed on the direction. To see why,
divide the total time between the first and last worker of each
reader grid, transfer time outside those windows and the remainder.

| Gather threads | Schedule | In reader windows | Transfers outside | Neither |
|---:|---|---:|---:|---:|
| 256 | Gated | 28.236 | 0.550 | 0.117 |
| 256 | Divided | 28.809 | 0.421 | 0.146 |
| 512 | Gated | 28.064 | 2.655 | 0.505 |
| 512 | Divided | 28.844 | 0.677 | 0.133 |

At 512 threads splitting cost 0.780 ms in reader windows while
saving 1.978 ms of exposed transfers and 0.372 ms with neither
active. Total transfer duration actually increased from 4.636
to 8.661 ms. The time concurrent with reading increased from
1.980 to 7.984 ms. The [register counts](hy41_execution.md#put-real-transfers-back)
explain why simultaneous residency is constrained. These windows
do not distinguish simultaneous work on different SMs from
simultaneous work on the same SM.

Holding the outgoing messages cost 0.563 ms at 256 threads and
0.474 ms at 512. Limiting read-ahead cost another 0.381 and 0.255 ms.
All eight rotations showed positive costs for each of those changes.
The individual costs depend on the order in which the constraints
are imposed.

The grouped 256-thread replay processes 6.791 GB in 28.903 ms,
or 235 GB/s of logical operands, with known messages and no matrix
arithmetic. The immediate-successor replay takes 30.320 ms, or
224 GB/s, even with unlimited temporary storage. Neither rate is a
hardware measurement of DRAM traffic. A design that keeps these
launches and waits has a measured shortfall before doing the math.
Changing the gather size alone saved just 0.063 ms on the most
constrained replay. The [live tile experiment](hy41_tiles.md) tests
both gather sizes with real projections and real sender deadlines.

## Reproduce the checks

Use the [scalar procedure](hy41_speculative.md#running-the-experiments-after-a-scheduling-change).
Build `hy41_spec_critical` explicitly. This target is separate from
`dgpp-serve`. The old matrix replays use a private copy of the
forward pass with the serial expert graph. The native comparison
captures the new graph and switches just its two expert products
back to the original functions on the control arms.

Measure the number of steps on the release first. The experiments
above used `DGPP_HY41_BURST_STEPS=43` on every rank. Set at most
one mode variable on every rank in a boot. Use the same TP4
deployment with the diagnostic executable, no other traffic, no
warm requests and a fresh log directory. Save the output of
`scripts/timed_load.py` as `series.json` with concurrency one,
class code and 100 tokens. Record the SHA-256 of the binary and
the PID and VmSwap of each rank before and after the requests in
`ranks-boot.log` and `ranks-final.log`. Each line has host, PID,
`VmSwap:`, swap in kB, `kB`, binary digest and path. Collect the
four operation streams and logs at shutdown.

| Variable set to 1 | Repeats | Arms 0 through 3 |
|---|---:|---|
| None | 18 | Unmodified, empty, one rank, all ranks |
| `DGPP_HY41_CRITICAL_FORK` | 18 | Empty transfer, empty both, delayed transfer, delayed both |
| `DGPP_HY41_CRITICAL_CLOCK` | 6 | Unmodified, reader, expert, both |
| `DGPP_HY41_CRITICAL_PIPE` | 18 | Unmodified, serial split, fork, joint |
| `DGPP_HY41_CRITICAL_PROGRESSIVE` | 18 | Unmodified, reject claims, first four, interleaved |
| `DGPP_HY41_CRITICAL_ADMIT` | 18 | Unmodified, target, draft, both |
| `DGPP_HY41_CRITICAL_NATIVE` | 18 | Serial, native, serial, native |

For each of the final four experiments first run a separate
six-reply boot of the same binary with `DGPP_HY41_CRITICAL_CHECK=1`.
Remove that variable for timing. The first two replies condition
the graphs. Each remaining sweep runs four complete replies in
the order 0132, 1203, 2310 or 3021. For native this gives eight
adjacent pairs with balanced order. Use the matching
[wire control](hy41_execution.md#reproduce-the-diagnostics)
for ordered expert IDs. The clock mode also accepts four
pulse-aligned PM samples in rank order, with
`DGPP_HY41_TRACE_STEPS=43` in a separate boot.

```sh
cmake --build "$build" --target dgpp_serve_app hy41_serial_control hy41_spec_critical
python3 -B tools/hy41/spec_critical.py "$delay" "$release"
python3 -B tools/hy41/spec_critical.py "$clocks" "$release" --wire "$wire"
python3 -B tools/hy41/spec_critical.py "$timing" "$release" \
  --wire "$wire" --validation "$audit"
python3 -B -m unittest discover -s tools/hy41
```

For the full-step accounting use a fresh
[calibrated trace](hy41_projection.md#measure-read-misses-in-each-speculative-interval)
from `hy41_spec_trace` at each period. Supply the 512-thread and
256-thread [deadline replays](hy41_execution.md#reproduce-the-diagnostics)
as the two inventory inputs. The optional second input enables the
replay table. The tools compare the complete proposal counts, cursor
path, response and width sequence across runs. Confirm the live route
lists in the separate numerical boot. The sampled graph does not
record a second copy of the lists.

For the last experiment, build `hy41_spec_wire` and use the same
five cold replies as the deadline study. Leave
`DGPP_HY41_WIRE_DEADLINES` unset, set
`DGPP_HY41_WIRE_CHAINS=1` on every rank and retain
`DGPP_HY41_BURST_STEPS=43`. Use a separate boot per setting of
`DGPP_HY41_WIRE_THREADS` (256 or 512). The diagnostic has a fixed
request order and cannot serve general traffic.

```sh
cmake --build "$build" --target hy41_spec_trace hy41_spec_wire
python3 -B tools/hy41/spec_regions.py "$trace" "$wire" "$release" \
  "$work"/rank{0,1,2,3}.raw --stream-gbps 234 --compact "$compact"
python3 -B tools/hy41/spec_chains.py "$chains" "$release" --wire "$wire"
```

These are development comparisons. The fabric ran one world at a
time, with no builds or other benchmarks during measurements. The
declared reference revision was
`a629f38ec83f09f49ba81f27b8e03bfd8fb46b9e` with local changes.
The table gives SHA-256 prefixes for source manifests and executables.
Each manifest covers tracked and untracked non-ignored files in the
build definition, sources, deployment, tests and Hy4.1 tools. All
ranks matched the executable, had zero process swap at both checks
and produced identical operation streams. The worlds were shut down
without restarting production. These runs are outside the published
benchmark campaign.

| Experiment | Source | Binary |
|---|---|---|
| Delays | `cbc21ce41f5692fd` | `41fbe8de39896a38` |
| Expert clocks and counters | `955817a370d08d1d` | `f8c51f80e1d9aa84` |
| Both branches | `9c4e588a77104c40` | `58f3d7a8567b0d3b` |
| Split | `40e9c2b633964a27` | `14200a4709a1a77f` |
| Progressive | `28f4d3b13bca4df8` | `262774f077eec382` |
| Admission | `755778aa0dc7c678` | `00849a1b87dd2033` |
| Recorded senders and deadlines | `89a0abd96b8330ce` | `9c5879cd0bcfa8b2` |
| Native uninstrumented | `654a62f401f254e3` | `a6eb8c1ea6227c79` |
| Serial uninstrumented | `654a62f401f254e3` | `5b0d47a842fc14d3` |
| Native counters | `654a62f401f254e3` | `da3214808883882b` |
| Native paired timing and audit | `decbf4f2be8ad1f6` | `c6b0aa571a4577fe` |
| Read and transfer chains | `45d1d134fb0440a1` | `8cdd5eab2b01ac5a` |

The measured serial executable used the ordinary server link command
with the serial forward object added. The later standalone control
target produced `860d128dd916451e`. CMake reserves space in the
server's runtime library path for installation. The standalone
diagnostic has no install rule. Only the dynamic string table,
dynamic metadata and build ID differed. Relinking the control with
the server's runtime path reproduced the measured executable byte
for byte. The normal server, trace, critical and wire targets each
rebuilt with the measured SHA-256 unchanged.
