# Overlap distributed decode across model families

**Design proposal.** Can four GPUs send the finished parts of an activation
while computing the rest, and use the resulting head start to finish a
speculative reply sooner? Test the same mechanism on two model families
before specializing any schedule. Keep the current serving paths as controls.

## Where the wait comes from

During [graph capture](../../src/engine/graph_engine.hpp), the engine installs
[GraphRecordReducer](../../src/engine/tp_bus.hpp). Today the model submits
the producer and then requests a collective. The graph recorder reuses one
device staging buffer across successive reductions. For RDMA writes,
[`gen_flight_pass`](../../src/net/collective_bus.cpp) waits for every staging
block to report ready before posting the transfer. Even when a receiver
can consume a message in parts, the sender still has that initial wait.

Changing the order of graph nodes alone cannot tell the bus which parts
are final. A producer has to declare ownership **before launch** and
publish progress **during execution**. Overlapping the wrong operations
can make the step slower. In the [Hy4.1 delivery experiment](../hy41_issue.md#compare-at-the-same-speculative-position),
two consumers each gained about 13 µs locally. One shortened the graph
and the other delayed it.

## Shared contract

| Owner | Information and responsibility |
|---|---|
| Model and kernel | Describe the operation, tensor layout, valid ranges and final writers. Declare which inputs a consumer needs together and which weight reads are independent. Keep numerical order and routing here. |
| [Graph recorder](../../src/engine/tp_bus.hpp) | Reserve the source and destination before the producer runs. Track their last readers, any in-place aliases, the capture variant and graph budget. Reuse storage only after its last use. |
| [Collective bus](../../src/net/collective_bus.hpp) | Plan ranges, rails, readiness, receive checks and completion once per captured shape. Use the same plan for GPU launch and CPU posting. Keep transport decisions out of model code. |
| Diagnostic | Identify each logical exchange by graph variant and capture ordinal. Map it to physical generations and the producer and consumer nodes. Use this map for both timing and replay. |

Start with ordered BF16 all-reduce and byte-exact all-gather of contiguous
rank-owned runs. Explicit gathers must stay gathers even at sizes eligible
for automatic two-stage reductions. Test that distinction around the
[320 KiB and 960 KiB thresholds](../../src/net/bus_kernel.hpp). A previous
[DeepSeek warm-up stall](flash-1214-decode.md#sharing-projected-columns-during-decode)
occurred when the CPU and GPU disagreed on how many blocks would signal.

Use payload size, ownership, producer capabilities, consumer dependencies,
topology and available resources to choose a schedule. Keep actual request
count separate from verification rows. Neither the shared planner nor the
analyzer should require a model name, layer count or fixed exchange order.
An unannotated producer retains the current whole-buffer path.

## First live implementation

1. Assign contiguous runs to the blocks that finalize their values. A run
   becomes eligible only after every contributor has finished, including
   both sides of a shared edge chunk. Never wait inside a block for a block
   that might still need its resources to launch.
2. Compare device-local output followed by coalesced staging of ready runs
   with direct publication into transport storage. Charge the producer,
   readiness bookkeeping and extra network posts. The
   [recorder's earlier measurement](../../src/engine/tp_bus.hpp) found that
   directing scattered GEMV stores to pinned memory took 97 µs versus
   76 µs for device output.
3. Post complete runs in the current generation. Preserve ring reuse
   fences, per-chunk generation, index and integrity checks, timeouts
   and failure propagation. Require both local completion and all
   required posts before retiring a generation.
4. Release consumers only for verified ranges. Preserve full-row joins
   for normalization and the original rank order for sums. Overlap
   independent weight reads only where measured GPU resources allow it.

## Prove reuse and measure the opportunity

Start on four GB10s with two rails, one client and each deployment's
adaptive speculative decoder enabled. Use the same capture, replay and
reporting implementation for these workloads.

| Deployment | What exercises the shared path |
|---|---|
| [Hy4.1 Flash](../../deploy/cluster_hy4.1-flash_bf16_w4.example.json) | [Packed BF12 projections](../../src/models/hy41/projections.cu) produce 400 or 432 attention values per rank per row. Include the latent and attention reductions, verification and DFly. |
| [DeepSeek V4.1 Flash 1214](../../deploy/cluster_deepseek-v4.1-flash-1214_mxfp4-fp8_w4.example.json) | [Paired FP8 projections](../../src/models/dsv41/csa2_layer.cu) produce 448 values per rank per row on eligible graphs. Include hidden-state reductions, verification and drafting. Measure Engram storage delays separately. |
| [Qwen3.8 27B](../../deploy/cluster_qwen3.8-27b_nvfp4_w4.example.json) | Check the dense attention and MLP reductions with DFlash2. This tests whether the design assumes routed experts or a particular gather sequence. |

First record when each range becomes final, when the host can post it,
when peers verify it and when the consumer first needs it. Compare the
native graph against an instrumented control with every wait intact.
In private replay buffers, advance sender availability, delivery and
consumer release separately and together using verified recordings.
Retain live arithmetic and actual transfers and check both against the
recording. Measure interaction effects directly. A replay that uses
future values estimates opportunity only.

Then restrict sends to the measured final-writer times. If the gain
disappears, identify which dependency or resource absorbed it before
choosing a different producer layout. A live comparison must use only
current inputs. Audit delivered words, routes where applicable, draft
proposals, accepts, cursor advances and committed token IDs.

Use paired, unprofiled whole replies on multiple prompt classes. Report
committed engine decode tokens/s, cold prefill seconds and byte counts
separately. For the [Hy4.1 code control](../hy41_indexed.md#how-much-of-the-savings-survived),
90% of the 234 GB/s read reference at unchanged work requires about
32.72 ms/step or 70.37 decode tokens/s. Establish an independent
budget for each other workload. Require a repeatable whole-reply gain
on at least two families before claiming a general performance win.
Check the recorded plan actually ran on both. Keep slower shapes on
their existing paths and follow the [campaign method](../benchmarks.md#workload-and-timing)
for published results.
