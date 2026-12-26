# Can the matrix consumer hide the transfer in Hy4.1 Flash?

Early weight loading hid some of the transfer time. Full staging
still lost 2.46 ms per speculative step against the original graph.
The decisive observation was that changing the small products shifted
work into attention. [Replacing product groups independently](#test-the-coupling-between-projections)
identified this interaction. The timing of one kernel alone would
have pointed to the wrong optimization.

This is a development experiment on the [TP4 deployment](../deploy/cluster_hy4.1-flash_bf16_w4.example.json).
It measures one client with adaptive depth-three DFly enabled. The baseline is the
original graph in the same process as the interventions. Every live schedule runs
the real model, verifier and next draft. No recorded activation supplies a live
calculation. For context see the [full-step budget](hy41_execution.md).

## What counts as an interval

Choose exchange 100 (zero based) before measuring the intervention. This is
a middle sliding-attention interval without an Engram insertion. Time the
first latent reduction's entry through the last block of the fifth exchange.
Include the paired expert output, output gather, residual and normalization,
low-dimensional projections and gather, gate and attention, attention output
reduction, next feed-forward input, router and input gather. The router and
the last gather can finish in either order. A second measurement starts at
the previous gather's completion and ends at the next latent reduction's
entry, enclosing **both** adjacent expert scans. Use this wider time to
detect displaced work. Adjacent wide measurements overlap.

Apply each schedule to all 28 such intervals in the same graph. Report the
preselected one separately. Repeat the first experiment with just interval
100 changed. Leave the other target transfers, verification and drafting
on their original schedules.
Keep all transfers on the deployed 512-thread gathers and
256-thread write reductions.

Each GPU reads 65,216,512 bytes of principal matrices per interval.
The modified path assigns a weight tile and its product to the same
thread block. Multiple grids form the pipeline. A programmatic graph
edge lets a consumer read immutable data while the producer is active.
The dependency wait still precedes the first mutable read. Each grid
retires after its product. The hybrid expert output already loads the full
matrix before its wait. Leave this path in place. Change the five remaining
packed consumers. Keep the independent KV-B reader, the actual KV append,
attention, router, tile builder, expert reads and all communication.

| Work assigned to the read replay | Bytes per GPU |
|---|---:|
| Paired expert output | 3,538,944 |
| Low projections and gate | 20,717,568 |
| High query, key and value maps, output projection | 32,505,856 |
| Feed-forward input and router | 8,454,144 |

The live gate can overlap the low gather. The stricter replay groups it
with the low projections before that exchange. The replay uses the
actual operands, reduces the reads to checksums and transmits recorded
senders. It measures a particular alternate schedule. It gives neither
a lower bound on latency nor the isolated cost of arithmetic.

## Match the comparison

All four ranks had zero process swap, matching process hashes, identical
operation streams and an otherwise idle fabric. Use cold, single-client
100-token code replies. Check the response against the release. Match
all 43 decode launches, row counts, cursor advances, proposal attempts
and acceptances. The workload commits 99 decode tokens. The live clocks
below exclude prefill. They are private diagnostic timings.

* Check values in a separate six-reply boot. Condition twice, keep the
  third reply as the original, then compare the three interventions
  word by word at the same step. Capture each sender's local portion
  before publication and every delivered word after the collective.
  Also compare both the gate and high query before scratch reuse, plus
  router IDs and FP32 weights. This covers 27,152 16-bit words per
  verified row and interval. Record the actual ordered expert lists at
  all 41 layers. Compare them with the wire replay at every step.
* In timing boots remove these observers. After two conditioning replies
  rotate whole replies in orders 0132, 1203, 2310 and 3021. Compute elapsed
  times within each GPU, then average. Pair schedules within each sweep.
  Full-step engine time includes all positions. No transfer replay
  contributes to engine time.
* The matching 512-thread [wire replay](hy41_execution.md#require-each-transfer-to-wait-for-its-own-product)
  checked 657,728 deliveries. Time the first active worker or transfer
  through the last of the two for each range. Including all idle handoffs
  up to the neighboring expert reads changes the immediate-successor
  mean from 312.53 to 314.93 µs.

| Wire replay | Selected µs | Mean of 28, µs | Mean matrix GB/s |
|---|---:|---:|---:|
| One read group between expert scans | 323.56 | 325.56 | 200.32 |
| Read at most one product interval ahead | 312.41 | 312.53 | 208.68 |
| Same with an 18 MiB limit | 315.11 | 317.81 | 205.21 |

At the [234 GB/s continuous-read reference](hy41_execution.md),
65,216,512 bytes would take 278.70 µs. Even the one-interval-ahead
wire replay costs another 33.82 µs on average. The original 364.79 µs
in the next table differs from this replay by 52.26 µs. Matching it
across 28 intervals would save about 1.46 ms per step if no other time
changed. Compare this with the roughly 6 ms difference between the
full original step and reading its entire 6.791 GB at 234 GB/s. These
are budget calculations. The rates use matrix payload divided by time.
We did not measure traffic directly at the DRAM controller.

## Full first block and shared tails

Read and decode the first 1,024 channels in registers. Stage the remaining
two blocks of the low and feed-forward input matrices with asynchronous
copies to shared memory. Use one warp per eight low projection channels,
50 blocks in total. The feed-forward input uses 48 blocks of three warps.
These reserve 24 and 72 KiB of dynamic shared memory per block respectively.
The query fits in registers. Stream the remaining gate and output blocks
during calculation. The compiled kernels used 164–168 registers per thread,
with zero reported local or stack allocation. These resource counts
describe capacity. Timing the graph tests whether overlap paid off.

Match the old readers by base address and byte extent. Removing them
eliminates 979,894,272 bytes of scheduled reads across 28 intervals.
This count includes cache hits. Keep the other side-stream dependencies.
Both new schedules fork the gate and low projections from the same
normalized activation. Only the incoming edge type differs between the
late and early schedules. The hybrid output is identical in every arm.

| Schedule | Selected µs | Mean of 28, µs | With adjacent experts, µs | Engine ms/step |
|---|---:|---:|---:|---:|
| Original | 362.17 | 364.79 | 1181.10 | 35.088 |
| Remove readers only | 409.72 | 413.23 | 1227.97 | 36.380 |
| Same removal plus new arithmetic, late | 484.78 | 490.09 | 1300.26 | 38.468 |
| Same arithmetic, early | 451.77 | 456.95 | 1267.78 | 37.549 |

Early issue recovered 33.14 µs per interval and 0.919 ms per engine
step versus late issue. All four sweeps agreed. Removing the old readers
cost 48.44 µs and switching to the new late arithmetic and fork cost
76.86 µs. The net loss was 92.16 µs per interval. Including both expert
scans still showed an 86.68 µs loss.

With **only interval 100 changed**, all 40,728,000 checked words
matched. The original took 361.49 µs. Removing readers alone cost
50.47 µs. The new late and early paths took 495.47 and 458.56 µs.
Early lost 97.07 µs compared with the original, or 93.12 µs in
the wider window. The loss held in all four sweeps. The intervention
does not depend on changing neighboring intervals to reproduce it.

In a separate 20 µs counter run, integrate L2 read-miss sectors over the
40 interior positions per reply. Align the clocks with pulse trains at
both ends. Sampling increased the baseline interval from 364.79 to
423.25 µs. Use the unprofiled run for timing. These counters include
all activity and the endpoints cut across sample periods.

| Schedule | Through low gather entry, MB | Then to attention reduction entry, MB | Rest through input gather, MB | Whole step, MB |
|---|---:|---:|---:|---:|
| Original | 11.14 | 47.11 | 10.12 | 6876.55 |
| Remove readers only | 5.87 | 51.71 | 10.41 | 6861.63 |
| Late | 21.92 | 36.35 | 12.81 | 6889.05 |
| Early | 21.47 | 36.85 | 12.53 | 6890.15 |

The early schedule moved 10.33 MB into the first segment versus the
original. It added just 13.60 MB over an entire step. The total interval
estimate for the early arm was 70.86 MB, or 70.73–71.01 MB with both
endpoints shifted by ±5 µs. A window can include a neighbor's traffic.

## Change which product gets to run

Keep the five new kernels and the removed readers. First make the
gate wait for the low projections. Then allow consumers to start
when all predecessor blocks have started, keeping the activation
wait. Apply that rule to both residual chains and the unpack and
norm chain as well. The gate retains the low projection dependency.

| Schedule | Low product µs | Low gather µs | Attention µs | Mean of 28, µs | Engine ms/step |
|---|---:|---:|---:|---:|---:|
| Original | 32.92 | 30.48 | 183.18 | 364.36 | 35.066 |
| Fork | 105.68 | 18.88 | 188.54 | 457.42 | 37.608 |
| Ordered | 45.52 | 34.48 | 254.16 | 481.08 | 38.248 |
| Ordered with earlier admission | 30.89 | 35.23 | 261.11 | 464.63 | 37.782 |

Ordering saved 60.16 µs before the gather. The gather and following
attention together cost an extra 81.22 µs. Total time increased in
each sweep. Earlier admission recovered 16.45 µs on average.

## Retain the original readers and calculation loop

Move just the first 1,024-channel packed load above the activation wait.
Keep the same output layout, activation staging, dot product order and
reader kernels. Next try launch completion on the incoming chains.
Finally allow 32 of the gate's 128 blocks to run with the low projection.
These 4.72 MB approximate the extra 5.27 MB that the original readers
moved into this period in the counter experiment. The other 96 blocks
wait for both the low projection and this prefix.

| Schedule | Selected µs | Mean of 28, µs | With adjacent experts, µs | Engine ms/step |
|---|---:|---:|---:|---:|
| Original | 365.05 | 366.53 | 1183.93 | 35.177 |
| First block | 367.58 | 367.70 | 1184.07 | 35.176 |
| Earlier chain | 366.41 | 368.56 | 1187.13 | 35.236 |
| Split gate | 366.07 | 370.12 | 1189.31 | 35.296 |

Starting the first block early was effectively tied with the original
for the full step. The gate split saved 14.31 µs in attention relative
to the earlier chain. The low gather grew by 13.22 µs. The interval
as a whole grew in all four sweeps. Keep the original dispatch.

## Substitute products inside the live graph

The wire replay removes much of the model. To isolate the packed products
more closely, record their actual BF16 outputs during conditioning. Use
13,200 words per row and interval, indexed by the same step and layer
in subsequent cold replies. Leave the attention computation, residual
state, normalizations, router, real experts and all five transfers in
place. A consumer still waits for its input producer before publishing
the saved result. Check all observations against a separate original
reply, including the complete ordered tile lists. These counterfactual
graphs are valid **only** for the measured sequence. They cannot serve
requests.

The read replacement uses 192 blocks of 128 threads. Read every packed
16-byte vector in 16 KiB strips and retain a checksum per warp. Keep
the old readers. Allow the paired products to read before their wait.
In the next schedule also advance the other reads through the residual
and unpack chains. The final bypass restores results without reading
these matrices and removes their side readers.

| Schedule | Selected µs | Mean of 28, µs | With adjacent experts, µs | Diagnostic ms/step |
|---|---:|---:|---:|---:|
| Original live computation | 364.32 | 365.96 | 1182.41 | 35.113 |
| Read weights, restore results | 336.17 | 336.26 | 1162.32 | 34.472 |
| Read weights earlier, restore results | 363.09 | 364.39 | 1188.66 | 35.223 |
| Skip weights, restore results | 151.86 | 152.99 | 984.91 | 29.387 |

Replacing the packed math saved 29.69 µs per interval, 20.09 µs including
the adjacent expert work and 0.641 ms per step. The change includes
different grid shapes, weight access patterns and result restoration.
It cannot be interpreted as pure arithmetic cost. Earlier admission
cost 28.13 µs, including 17.18 µs in the attention reduction alone.
Even the replacement without these six weight streams spent 152.99 µs
on remaining work, dependencies, restoration and transfers. It would
be wrong to add this time to a bandwidth floor because work overlaps.

### Test the coupling between projections

The first replay saved almost 15 µs in the low projection and less than
one µs in the period between the low gather and attention reduction.
This timing breakdown suggested that the smaller products accounted
for most of the potential gain. Test that inference by independently
substituting each group while keeping the original readers. Use the
same checksum loops and stored results as the preceding read control.

* The small group covers the paired expert output, low projections and
  paired feed-forward input, totaling 10,690,560 bytes per GPU.
* The large group covers the gate, high query and attention output,
  totaling 44,040,192 bytes per GPU.

| Restored group | Before low gather, µs | Attention after low gather, µs | Mean of 28, µs | With adjacent experts, µs | Diagnostic ms/step |
|---|---:|---:|---:|---:|---:|
| Neither | 32.87 | 185.36 | 365.82 | 1182.73 | 35.120 |
| Small only | 17.82 | 205.37 | 361.14 | 1186.88 | 35.156 |
| Large only | 32.91 | 173.03 | 349.56 | 1166.37 | 34.674 |
| Both | 17.87 | 184.35 | 334.48 | 1159.82 | 34.395 |

The first two columns measure the gaps between successive exchanges.
The small group alone shortened the low projection by 15.05 µs and
lengthened the subsequent attention by 20.01 µs. Its full-step cost
increased by 0.035 ms. The large group alone saved 0.447 ms per step.
Replacing both groups saved 0.725 ms. The additional 0.314 ms relative
to the sum of the two independent effects is an interaction. The
interaction in the five-exchange window was 10.39 µs on average and
favored the combined change in every sweep. Charging the whole saving
to the kernels inside the time ranges that shrank would misidentify
the opportunity.

### Run the small projection with independent warps

On the real graph, assign eight complete output columns to one
independently scheduled warp. This spreads 50 useful warps across
50 blocks. The original used 13 four-warp blocks with two unused
warps. Keep every reader, product and transfer. Preserve the dot
product order. Compare that change by itself, then move the first
packed block above the dependency wait, then also advance the
incoming output gather and residual chain.

| Live schedule | Low projection µs | Mean of 28, µs | With adjacent experts, µs | Engine ms/step |
|---|---:|---:|---:|---:|
| Original | 32.84 | 364.43 | 1181.52 | 35.088 |
| Independent warps | 32.44 | 365.35 | 1182.51 | 35.116 |
| Also load early | 30.76 | 365.38 | 1182.55 | 35.119 |
| Also advance the chain | 30.39 | 363.60 | 1180.95 | 35.085 |

The last schedule saved 0.66–1.12 µs per interval in the four sweeps.
Full-step differences were −0.021, −0.012, +0.035 and −0.014 ms.
This is insufficient evidence for a serving change.

### Restore one attention product at a time

Test each member of the large group independently. Leave the other five
packed products intact. The output's effect persisted through the next
expert and all four complete sweeps. The attention gate and query were
less consequential for this workload.

| Restored product | Mean of 28, µs | With adjacent experts, µs | Diagnostic ms/step | Difference from original, ms/step |
|---|---:|---:|---:|---:|
| None | 366.66 | 1183.98 | 35.155 | |
| Gate | 362.39 | 1179.77 | 35.033 | −0.122 |
| High query | 365.24 | 1183.02 | 35.121 | −0.034 |
| Output | 354.96 | 1173.22 | 34.863 | −0.291 |

At the preselected interval the output replacement saved 13.46 µs.
Over the 28 intervals its saving was 11.70 µs, between 9.00 and
13.06 µs by sweep. Full-step differences were −0.307, −0.114,
−0.353 and −0.391 ms. This isolates the effect of a replacement.
A real implementation must still compute the projection.

### Run the real output projection in two fresh boots

The output projection has 4,096 input channels. It stages activations
in two shared buffers. Test direct register loads instead. Independently
test early issue of the first packed block during the preceding value
projection. Hold the weights, grid dimensions, dot product order, side
readers and transfers fixed. Use the same binary for both timing boots.

| Live output path | First µs per interval | Repeat µs per interval | First engine ms/step | Repeat engine ms/step |
|---|---:|---:|---:|---:|
| Original | 366.25 | 365.92 | 35.146 | 35.128 |
| Direct activations | 365.46 | 366.65 | 35.122 | 35.184 |
| Early weights | 367.55 | 367.35 | 35.199 | 35.177 |
| Both | 366.05 | 365.46 | 35.152 | 35.102 |

The first boot suggested a 0.024 ms gain for direct loads. The repeat
lost 0.056 ms. Early weights alone lost time in both. The combination
won five of eight engine sweeps, averaging a 0.010 ms saving per step.
None reproduced the improvement seen when restoring the output.
The original path remains the default.

## What the experiment establishes

The staged pipeline performs the real arithmetic and executes all five
exchanges. In each 28-interval numerical boot, all 1,140,384,000 checked
16-bit words matched. All 41 expert lists matched across ranks and
positions. The experiment rules out expanding this particular full
staging design to the entire model on the evidence available. The
timing results show that an early read can help its own consumer and
still delay other work that the same step needs.

Two measurements delimit the next problem. Replacing six packed
products and still reading their matrices saved 0.64–0.73 ms across
the full step. With the remaining live dependencies this took
334–336 µs per interval, compared with 313 µs in the immediate-successor
wire replay. The two replays change different parts of the graph.
Subtracting them cannot assign the remaining time to communication
alone. Neither result establishes that the remaining gap is irreducible.
The [live tile experiment](hy41_tiles.md) follows the sender, transfer
and downstream consumer together on the updated expert graph. It also
checks how much a gate block's shared memory reservation costs.

## Reproduce

Use the [single-client procedure](hy41_execution.md#reproduce-the-diagnostics).
Build `hy41_spec_interval` and `hy41_spec_wire` as separate diagnostic
executables. Use the same template throughout. Check the rank process
hashes, swap, cold prompt, idle fabric and operation streams. In each
world issue the identical code request at concurrency one with 100
output tokens, no extra warm requests and the specified repeat count.
Set `DGPP_HY41_BURST_STEPS=43` before launching each world.

1. For the wire boot set `DGPP_HY41_WIRE_THREADS=512` and
   `DGPP_HY41_WIRE_DEADLINES=1`. Use five repeats.
2. For the interval boots set `DGPP_HY41_INTERVAL_ALL=1` to cover the
   28 sliding intervals. Unset it to change only interval 100.
   With no schedule flag the four arms are original, removal, late
   and early. Select exactly one of the following for the other
   experiments. Set `DGPP_HY41_INTERVAL_ORDER=1` for ordering,
   `DGPP_HY41_INTERVAL_PIPE=1` for the original compute loop,
   `DGPP_HY41_INTERVAL_SPREAD=1` for independent low projection warps,
   `DGPP_HY41_INTERVAL_OUTPUT=1` for the output path,
   `DGPP_HY41_INTERVAL_REPLAY=1` for saved product outputs,
   `DGPP_HY41_INTERVAL_GROUPS=1` for the two-group comparison or
   `DGPP_HY41_INTERVAL_ATTENTION=1` to restore one attention product.
   The last three modes are valid only on this fixed cold sequence. They
   produce no valid serving benchmark.
3. For each schedule run six replies with `DGPP_HY41_INTERVAL_CHECK=1`
   in a dedicated boot. In a second boot unset that flag and use 18
   replies. Each graph executes only after its input pointers,
   shape, owner ranges and dependencies have been checked.
4. For a separate counter boot repeat the 18 replies with
   `DGPP_HY41_TRACE_STEPS=43`. Collect 20 µs L2 read-miss samples
   in rank order and pass the four files with `--counters`.

Run the report after shutdown. Supply the cold reference containing
`free1.json`. The analyzer checks output, graph sequence, rank
agreement, byte totals, every paired position and the numerical boot.

```bash
python3 -B tools/hy41/spec_interval.py "$timing" --reference "$release" \
  --wire "$wire" --audit "$numerical"
python3 -B -m unittest discover -s tools/hy41
python3 -B tests/python/pdl_wait_audit.py
```

### Build identities

Base revision `a629f38ec83f09f49ba81f27b8e03bfd8fb46b9e` with local
changes. The SHA-256 prefixes identify the build input manifest and the
executable. Numerical and timing runs used the same binary for each row.

| Experiment | Source manifest | Executable |
|---|---|---|
| Wire, 512 threads | `89a0abd96b8330ce` | `9c5879cd0bcfa8b2` |
| Full staging and counters | `81ff225bb02779e5` | `b84b94e27a886527` |
| Ordering | `a966aa2caacf9e47` | `64ab530338a48f7b` |
| Original loop | `ecc43578eec357a4` | `e47f332ba6e402ae` |
| Saved products | `ab32238ae99a58bf` | `658b23b0f99a5577` |
| Saved groups | `81b620bbf6cc5691` | `762aefe47dd6c5b7` |
| Independent low warps | `53809317c93c3b2e` | `454653fcbe07186b` |
| Single attention products | `56707ea03f216c48` | `263bb5ce94518ec5` |
| Output implementation | `258da2fb307c5886` | `d9247778ba5d4a01` |
