# Sizing and optimizing a DGPP model

Use this with the [port checklist](adding_a_model.md). Start with a correct
plain target and basic collectives. Keep a reproducible control as the
implementation changes. Record decisions in the family plan and keep raw
runs, traces and temporary configs under ignored storage.

## Decide which worlds to ship

Evaluate **one, two and four nodes** for each weight format. Each GB10 has
its own unified memory. The [benchmark cluster](benchmarks.md#hardware-and-configuration)
reports about 121 GiB of OS-visible memory per node. Check the actual
nodes, available memory, RoCE links and storage. A Spark cannot allocate
from a peer's spare capacity.

1. Inventory each tensor's stored bytes from the checkpoint headers. Count
   scales, metadata, padding and aliases. Separate the full disk footprint,
   resident representation and bytes touched per step. All resident MoE
   experts count toward capacity. Only the experts used by a pass contribute
   to its minimum weight traffic. Account for file-backed lookups separately.
2. Draw the placement for each world. Check head groups, projection and
   vocabulary alignment, expert ownership, rank-local padding and collective
   support. Account for replication where a dimension cannot split evenly.
   For example, Glimmer's two KV heads allow four ranks by sharing a KV
   head per adjacent pair. Price the replicated cache on both ranks.
3. Sum the actual local weight slices, replicated and expanded weights,
   assistant, screen, vision and persistent state per rank. Budget KV pages
   at the pool capacity, prefix snapshots and per-slot state. For ordinary
   equal-width K/V, bytes per token per layer are
   `2 × local KV heads × head width × bytes per element`. Use the actual
   allocator for page rounding, quantization scales, compression, rings and
   recurrent state. A sliding read window alone saves no allocated pages.
4. Budget concurrent allocations by phase. Include loading and repacking
   scratch, graph pools, activation and prefill workspaces, communication
   buffers, runtime and driver overhead and configured headroom. Use the
   larger of peak load and peak serving memory. Compare each rank with
   its own available bytes and keep the **smallest remaining margin**.
   Avoid counting allocations already deducted from available memory twice.
5. Choose useful context, output reserve, slots, prefix capacity, prefill
   limits and draft settings per world. If a shape fails, revisit placement
   and the tunable budgets while preserving the workload and numerics.
   Keep a viable smaller world even when another is faster. When none fit,
   explain the limiting geometry or bytes and what would change the result.

Record this table in the plan. Use actual numbers, identify the tightest
rank and give the reason for each rejected or untested world.

| Nodes | Placement | Peak load / serve GiB | Available / spare GiB | KV tokens / slots | Boot and load result | Template or constraint |
|---:|---|---|---|---|---|---|
| 1 | | | | | | |
| 2 | | | | | | |
| 4 | | | | | | |

Two examples show why dividing the download by the node count can mislead.
[NemoChonk](nemochonk_plan.md#checkpoint-census-and-placement) has 240.5 GiB
of payload. Even a perfect two-way split consumes 120.3 GiB per node before
replication and runtime allocations. It ships on three and four nodes. Conversely,
[DeepSeek 1214](model_cards/DeepSeek-V4.1-Flash-1214.md#prepare-the-checkpoint)
has about 475 GiB on disk. It serves text on four nodes with file-backed
Engram tables and omits the vision tower. Include the live page cache
and fault latency in such a design.

Check how the checkpoint was partitioned before slicing it for a new world.
The [Avifenesh weight layout](deepseek_v41_avifenesh_plan.md#weight-contract)
uses different bit widths within an expert, stores gate and up tiles in
two blocks and references two base-model shards. Reconstruct a few complete
projections independently, then compare slices and scales on both sides of
a stored boundary and across it. Verify companion revisions even when the
model and tokenizer configs match.

Use the [deployment naming rules](../deploy/README.md) and put the exact
model ID, world size and measured engine settings in each JSON. Leave site
paths, hosts and credentials out. Check the target and companion revisions
on all ranks with `scripts/download_model.py --config "$cfg" --verify-only`.
Resolve the template and run the itemized plan on each corresponding host
with its actual rank, cache environment and the same resolved JSON.

```bash
scripts/dgpp-cluster resolve --config "$cfg" > "$out/cluster.resolved.json"
"$bin" --config "$out/cluster.resolved.json" --rank "$rank" --memory-plan
```

Use a fresh ignored output directory and the selected release binary.
[Standalone plans](operations.md#memory-on-a-serving-node) can overstate
available space before the bus and libraries initialize. Confirm with
`doctor`, a cold image build, a warm restart and real requests at the
configured capacity. Check the shortest and longest supported prompts,
concurrent admission, prefill during decode and a burst draining to C1.
Recheck the plan after changes to graphs, layouts or scratch.

## Run a short experiment

Write down the observed cost, suspected cause in code, expected saving,
what would falsify it and which outputs must agree. Choose probes that
exercise the affected shapes, including a control shape outside the change.
Measure repeated control runs first to learn the noise. Save source revision,
local diff if any, binary SHA-256, checkpoint revisions, resolved options,
input hashes, seed, request order and cache state with each result.

Record the initial service state with `scripts/dgpp-cluster status`. Finish
building the release server before timing. Run one world at a
time with `DGPP_NO_SWAP=1` and fresh launcher logs. Use the same explicit
`--config`, `--bin` and `--log-dir` for `scripts/dgpp-cluster up` and
`down`. Ensure teardown on failure. Verify each rank's executable and swap
before and after, then compare operation streams at shutdown. Keep builds,
other worlds and unrelated workloads off the fabric during timing.

For a short comparison, point these clients at the isolated listener.
Use a fresh `$out` per boot. Reuse `$tag` and the prompt sequence across
matched fresh boots. Pick one low-acceptance and one high-acceptance class
from the baseline. This example assumes chat and code, eight clients and
prepared GSM8K data.

```bash
python3 scripts/timed_load.py "$host" "$port" --classes chat,code \
  --concurrency 1,8 --max-tokens 128 --repeat 3 --json-out "$out/decode.json"
python3 scripts/serve_prefill_probe.py "$host" "$port" 2048 8192 \
  --no-think --tag "$tag" --repeat 2 --json-out "$out/prefill.json"
```

Inspect the actual prompts and replies. Glimmer needed its native visible
recipient to prevent a second turn. A shared system prefix could also fill
a KV block before the probe ID changed. Vary the ID early, confirm every
cold probe reports zero cached tokens and all prompt tokens computed, and
test identical repeats separately for expected reuse. Keep the task and
output budget fixed. Reject timings that count hidden reasoning, empty
answers or malformed class output as useful work.

### Compare with another engine

Reproduce the other client's prompts, endpoint, token budgets, sampling,
concurrency and timing boundaries where possible. Record differences in
weights, routing, hardware and cache state. Prefer a run with all selected
experts active when the target requires them. Keep time to first nonempty
token and first-to-last stream throughput separate from engine prefill and
decode. Measure the effect of a change with paired local runs.

Check the server's actual token counts. An [8K probe](deepseek_v41_avifenesh_plan.md#two-spark-engram-prefill)
can cross an 8,192-token chunk limit while an exact 8,192-token request
fits in one chunk. Probe just below, at and above a suspected boundary.
Use repetitive prompts to isolate a mechanism. Choose settings on a mix
of tasks and check them on held-out requests.

## Find the limiting resource

- **Decode.** Reconcile counters with requests. Divide
  `tokens_generated - prompts_prefilled` by decode step time in seconds.
  Break this into committed tokens per pass and ms per pass. Group by live
  slots, physical graph rows including padding, verification depth and
  context. Count a packed step once. Track prefix acceptance by position,
  rescored candidates, rejections and wasted target rows. For sampled
  decoding retain the distribution the draft actually used.
- **Prefill.** Measure cold engine seconds separately. Track actual length,
  chunk and snapshot cuts, attention work, repeated projections, reused
  pages and idle versus busy budgets. Check the impact on a concurrent
  decoder. Record time to first token separately if client latency matters.
- **Attribution.** Use a separate Nsight Systems run with the launcher's
  `--head-wrap` and `nsys profile --trace=cuda --cuda-graph-trace=node`.
  Match graph replays to steps. Trace slow peers when needed. Measure
  exposed waits and overlap on the critical path. Summed kernel durations
  can double-count work. Compare intervals on each rank's own clock.
  Use [collective profiling](experiments/spark-tuning.md#collective-profiling)
  for the applicable transport, CUDA events for isolated timing and Nsight
  Compute for specific counter questions. Confirm results with tracing off.
  The [Hy4.1 replay diagnostic](hy41_projection.md#replaying-a-live-tp4-step)
  shows how to replace an exchange with its recorded result, check every
  local contribution and time the original route list with only the packed
  weight reads. Pair by token position before averaging. The number of
  distinct experts can change substantially between adjacent steps.
  If a schedule moves work across a timing boundary, use the complete
  graph span. In the [live Hy4.1 experiment](hy41_projection.md#what-can-overlapping-entire-branches-save)
  a 5.14 ms reduction between exchanges included work moved ahead of
  the first timestamp. The full graph saved 1.42 ms.
  The [matrix replay](hy41_projection.md#fixed-weights-and-dependency-costs)
  varies launch boundaries while retaining the addresses and routes of
  each real step. The [decode sweep](hy41_projection.md#separate-request-width-from-prompt-mix)
  varies request concurrency while keeping the complete prompt set
  fixed. Check the first update times for staggered admission before
  attributing all counter activity in a burst to decode.
- **Limits.** Calibrate sustained read bandwidth, shape- and dtype-matched
  math throughput and collective latency by message size on these nodes.
  The CI build offers `micro_mem_bw` and `micro_gemm_peak` when benchmarks
  are enabled. Compare required bytes / bandwidth, operations / throughput
  and the measured communication floor. Take the maximum for fully
  overlapping work and add only serial dependencies. Distinguish modeled
  payload from counter-measured traffic. Check clocks, memory pressure,
  host scheduling and I/O before blaming an idle GPU or a long collective.

For example, [Glimmer on two nodes](model_cards/Muse-Glimmer-1.5-30B-NVFP4.md#decode)
took 52.89–52.97 ms per C1 pass across five classes. Chat committed 2.14
tokens per pass and JSON 5.80. To explain that gap, inspect proposal
survival and the marginal cost of another verification row. To reduce the
cost common to both classes, profile a fixed number of rows.

## Lessons from prior optimizations

Start with the cost you see in the trace. Look across model families for a
similar cause. Test the change both where you expect a gain and where you
expect it to stop helping. Derive thresholds again for each deployment.
The links give the original controls. Keep kernel timings, graph replays
and serving results separate. The tables shorten DeepSeek V4.1 Flash 1214
to DeepSeek 1214.

### Match expert work to the rows that actually run

Count useful rows, padded rows, blocks and weight tiles separately. Replay
the observed routing distribution, including the busiest expert. The
[DeepSeek 1214 EXL3 prefill path](deepseek_v41_avifenesh_plan.md#keeping-the-target-calculation-intact-on-two-sparks)
tiles only nonempty segments and gathers rows during rotation. This keeps
one hot expert from setting the launch size for every expert while retaining
all six routes, the shared expert and the original accumulation order.

| Model family | Change | Why it helped | Measured effect |
|---|---|---|---|
| Ergo EXL3 | [Size rotation grids by expert width](experiments/ergo-decode-profile.md#down-projection-input-rotation) | The shared row needed eight blocks. Each routed row had half as many columns and needed only four. | On four ranks the grid shrank from 72 to 40 blocks per token. At 25 rows the median rotation took 5.41 µs per call, down from 9.59 µs. |
| NemoChonk Nano | [Raise the expert tile height from 32 to 64](nemochonk_nano_plan.md#expert-work-and-fusion) | At 4,096 rows the larger tile cut weight tiles by 40% at the cost of 19% more padded arithmetic. Both projections reused the tile list. | Cold 8K prefill fell 2.6–3.0% on one Spark and 1.2–1.5% on four. At 522 rows results were mixed, so short spans kept the smaller tile. |
| DeepSeek 1214 | [Group both expert projections](experiments/flash-1214-decode.md#grouping-both-projections) | Up to eight routed rows shared each expert's weights. Wide verification passes provided enough repeated routes. | In an eight-client copy test with fixed drafts, the median 64-row step on rank zero fell from 175.91 to 147.44 ms. Check reuse again on less predictable text. |

### Eliminate copies and reuse values while they are live

On [Ergo](experiments/ergo-decode-profile.md#expert-throughput-and-stalls),
barriers accounted for about 31% of active warp cycles. Combining two
barriers changed median time by at most 0.13%. The projections already
processed 215–223 GB/s of weight payload against a 234 GB/s streaming read.
Look for traffic you can remove around such a kernel.

| Model family | Change | Why it helped | Measured effect |
|---|---|---|---|
| Hy4.1-flash DFly | [Keep one expanded short-K projection](hy41_flash_text.md#reusing-the-correction-output-projection) | The packed path requires a longer reduction axis. Expanding a 30,208 × 128 weight once per rank saves a round trip through scratch on every slot. | An extra 7.73 MB per rank cut local depth-three replay from 3.23 to 3.06 ms for one request and 4.10 to 3.90 ms for eight at 4K, before communication. |
| Hy4.1-flash sampling | [Reuse a stable radix order after a 1,024-token prefix miss](hy41_flash_text.md#host-decision-time) | Wider prefixes read the same ordering, preserving ties and exact counters. Concentrated rows avoid the histograms. | On one GB10 CPU core, diffuse 120,832-token decisions fell from 11.55 to 2.21 ms plain and 11.57 to 2.25 ms with a draft. This excludes the gather. Dispatch starts at 32,768 present IDs for pure temperature sampling. |
| Hy4.1-flash routing | [Visit all experts in small bands of tokens](hy41_projection.md#exact-router) | Eight rows and the entire gate fit together in L2. Register-resident selection keeps ties and normalization in expert order. | On GB10 with the 41 trained gates, median router time fell from 34.6 to 27.6 µs for one row and from 6.33 to 3.67 ms for 8,192. |
| Hy4.1-flash medium prefill | [Roll activation windows through shared memory](hy41_flash_native.md#rolling-the-activation-window-for-prefill) | Reusing each packed weight fragment over two groups of 16 tokens kept the working set small. | On TP4 shapes, 512 spread tokens fell from 8.91 to 6.90 ms and a repeated pattern from 7.53 to 6.39 ms. A 32-row tile lost 7% on concentrated 2,048-row chunks. Keep the larger tile once the average reaches 40 routes per expert. |
| Hy4.1-flash expert down projection | [Pair adjacent 32-channel loads](hy41_projection.md#pair-the-routed-down-projection-loads) | Four consecutive lanes now fill a 32-byte exponent sector and transpose the fragments in registers. This preserves both the packed format and the order of the dots. | At eight rows, cold rotated down products increased from 186 to 219 GB/s of L2 read misses. The full routed path on distinct experts fell from 1,630 to 1,538 µs. |
| Hy4.1-flash short expert products | [Issue packed weight planes before waiting for activation copies](hy41_flash_native.md#coalescing-the-short-expert-product) | A warp with adjacent elements of each packed plane makes better use of cache lines. Larger segments keep tiled products. | On a real TP4 layer, overlapping those loads with active-row copies cut the median C1 expert pass from 316 to 230 µs and C8 from 2,097 to 1,554 µs. |
| Hy4.1-flash routed experts | [Size the tile for uneven expert loads](hy41_flash_native.md#longer-expert-segments) | A 2,048-token prefill averages 64 assignments per expert. Many experts need a second tile at that height. | Trading a pipeline stage for 128 rows saved 4–8% in isolated expert passes on randomized and skewed routes. Evenly distributed assignments broke even. |
| Hy4.1-flash BF12 | [Group independent gate and up projections at the packed launch threshold](hy41_flash_native.md#grouping-projections-at-the-packed-launch-threshold) | Both read the same activation. Each 7.08 MB matrix falls below the common 8 MiB heuristic on its own. Combining their grids paid even though switching a single projection gave inconsistent results. | At four-rank dimensions on one GB10 the pair fell from 89.66 to 70.75 µs at one row and 103.55 to 76.94 µs at 32. At 33 rows both arms used the same prefill path. |
| Hy4.1-flash | [Share activations across 64 output columns in BF16 prefill](hy41_attention.md#wider-products-with-the-same-reduction-order) | A 128 × 64 tile reused the activation loads. Matching the decode kernel's permutation within each 64-channel run preserved exact results. A natural K order changed hashes. | On one GB10 at TP4 shapes, 1,024 queries after 8K fell from 8.37 to 5.94 ms per indexed layer and 6.87 to 4.51 ms per sliding layer. At 64 rows the 16-column product regressed, so tiling starts at 65. |
| Hy4.1-flash vision | [Retain softmax rows in registers and move bias into the residual update](hy41_flash_text.md#vision-tower-experiments) | Reusing exponentials avoided score reads. Removing the bias epilogue let cuBLASLt choose a faster plan at inner width 4,304. | A synthetic 1,536-patch encode fell from 94.71 to 65.32 ms on one GB10. The 24-patch case changed bytes, so small images retain the original path. |
| Ergo EXL3 | [Write the up projection directly into the exchange buffer](experiments/ergo-decode-profile.md#writing-the-activation-buffer-in-the-up-projection) | The producer already knew each logical slot. Accounting for the double-width shared slot eliminated a read and copy. | Removed 63 packing launches per pass. Paired graph replays saved 1.23 µs per layer at three rows and 6.02 µs at 25. The full-pass effect was within run variation. |
| DeepSeek 1214 | [Fuse residual update and projection](experiments/flash-1214-decode.md#updating-and-projecting-the-residual-in-one-pass) | The warp reused the rounded BF16 values in registers. A separate update remained where a draft tap or Engram gate read them first. | At three rows the update through partial sums fell from 6.91 to 4.12 µs. On four nodes, mean C1 engine decode across five classes rose from 103.62 to 104.44 tokens/s. |
| Muse Glimmer 1.5 NVFP4 | [Pack codes and scales in 64-row panels](muse_glimmer_plan.md#profiling-the-serving-graph) | Contiguous tiles improved reads without duplicating weights. Large prefill groups could fetch four panels at once with TMA. | The same eight-row gate and up kernel rose from 173 to 209 GB/s. With TMA, one-rank MLP products at 4,096 tokens fell from 1,060 to 785 ms. |
| NemoChonk Nano | [Update two recurrent state columns per warp](nemochonk_nano_plan.md#recurrent-state) | Both columns reused queries and keys. Keeping BF16 pairs packed through lookahead let one register hold both values until use. | On a 4,096-token span the prototype fell from 5.72 to 3.59 ms at 24 local heads. Six heads left only 24 blocks and regressed from 2.58 to 2.70 ms. |

Check every reader before reusing storage. Compare unused exchange slots,
padding and intermediate rounding points. For recurrence, compare output,
final state and rollback against single-token steps.

### Reduce attention traffic and repeated index work

Trace long prefixes separately. The [Nano indexer](nemochonk_nano_plan.md#four-head-index-scoring-at-long-context)
spent about 13 ms scoring at 8K and 3.856 s at 129,552 tokens on one node.
Separate scoring, selection and value accumulation before choosing a change.

| Model family | Change | Why it helped | Measured effect |
|---|---|---|---|
| Hy4.1-flash | [Keep partial attention centers in L2](hy41_attention.md#partial-centers-and-cache-capacity) | A 16-query tile reduced partial buffers from 32 to 8 MiB on a GB10 with 24 MiB of L2. The split and summation order stayed fixed. | At TP4 shapes, one indexed layer with 1,024 queries after 8K fell from 10.54 to 8.37 ms. Eight queries per tile cost more launches and 24 raised the buffer to 12 MiB. Both took 8.63 ms. |
| Hy4.1-flash decode | [Stage contiguous value channels](hy41_projection.md#stage-the-value-projection-by-channel) | Two warps share a 128-channel tile. Start reading the output projection during attention through four rows. | With a 124-token prefix and rank-zero weights, a local sliding graph took 310.47 µs before staging, 299.37 µs with staging and 288.80 µs with both changes. |
| Hy4.1-flash sliding attention | [Share both latent passes across all 16 local heads](hy41_attention.md#wide-sliding-attention-results) | Storing BF16 probabilities and FP32 gains reduced scratch per row from 512 to 20 KiB. This let 128 rows share a grid while preserving split order. The eight-head indexed layer slowed down on a second read. | On one GB10 at TP4 geometry, with 12 MiB projection blocks, an 8,192-row sliding layer fell from 36.02 to 24.59 ms. The new path starts at 17 rows. |
| NemoChonk Flash | [Keep token positions implicit in score scratch](nemochonk_plan.md#attention-state-and-images) | Each column already identified its token. Radix refinement reconstructed the tie-breaking ID in registers, leaving only the 32-bit score in memory. | Saved 384 MiB per rank at 96 queries and 1,048,576 positions. |
| NemoChonk Nano | [Pair four-head queries and load key fragments directly into registers](nemochonk_nano_plan.md#four-head-index-scoring-at-long-context) | A second query filled four unused matrix columns. Pairing alone saved no time. Direct loads also removed shared-memory staging. | At 524,288 keys the 96-query scan fell from 2.857 to 1.812 ms, but the four-query scan rose from 337 to 473 µs. One-node cold prefill at 129,510 tokens fell from 41.001 to 39.647 s. |
| DeepSeek 1214 | [Store probabilities, indices and softmax statistics per split](experiments/flash-1214-decode.md#separating-compute-from-waits) | Full FP32 value partials cost 32 KiB per split. The compact form needed 704 bytes. Short splits could also share query loads. | At 23 rows and 88 keys, isolated attention fell from 126.4 to 30.8 µs, then to 22.6 µs with shared loads. Live graph testing exposed a missing dependency. |
| DeepSeek 1214 | [Compensate a single attention pass](experiments/flash-1214-decode.md#engram-ownership-and-attention-accumulation) | Multiplying by both the rounded BF16 probability and its rounding residual reduced error while eliminating three partial vectors per head. | At 96 queries the kernel fell from 77.3 to 48.3 µs. Error against FP64 fell before the window merge, yet four of six greedy replies changed. Check the [numerics](#decide-whether-to-keep-the-change). |
| NemoChonk Nano | [Unpack visible FP8 pages into BF16 scratch once](nemochonk_nano_plan.md#sparse-attention) | Repeated selections reused conversions. A longer prefix increased the cost of converting pages that few queries used. | Including conversion, 4,096 queries with dispersed selections took 20–30% less time at 131,072 visible tokens and 34–45% more at 262,144. Clustered lists still benefited there. |

Test the changes separately and together. Check scores, histograms, ties,
masks, empty lists, tails and request boundaries. Verify both the scratch
fallback and the dependencies of every consumer in a captured graph.

### Trade local work for communication

Time the exposed transfer at the actual graph width. Replicating a small
projection can save a gather, while a gather can eliminate expensive
duplicate scans. Measure both choices at each world size.

| Model family | Change | Why it helped | Measured effect |
|---|---|---|---|
| Hy4.1-flash | [Split complete projection outputs by rank](hy41_projection.md#split-complete-output-channels) | Three shared and two latent projections used identical weights on all four ranks. Assigning output columns to owners preserved every dot product. Gather both inputs together, then combine both outputs before gathering. | The two exchanges per layer remove 1.088 GB of packed reads per rank per pass. With the accompanying expert and attention changes, measured C1 L2 read misses fell from 5.935 to 4.793 GB per pass. |
| NemoChonk Flash and Nano | [Assign each query to one rank](nemochonk_plan.md#distributed-index-selection) and gather 2,048 ordered logical IDs | One rank scored the full prefix for each query. Every rank mapped the result through its own page table. | [Nano on four ranks](nemochonk_nano_plan.md#communication-and-overlap-in-serving) cut cold prefill at 66,620 tokens from 11.451 to 10.643 s. At 8K no chunk started beyond the cutoff, so both runs scored locally. |
| NemoChonk Nano | [Compute the small output projection locally](nemochonk_nano_plan.md#communication-and-overlap-in-serving) | On four ranks the [gather](nemochonk_nano_plan.md#latency-collectives) took 13.35 µs at four rows and 25.62 µs at 32. Extra local weight reads cost an estimated 15 µs. | Replicating the output from 16 rows up while keeping the input gather cut C8 engine decode time by 1.7%. |
| DeepSeek 1214 | [Split each destination's quarter across both rails](experiments/flash-1214-decode.md#separating-compute-from-waits) | Reducing each quarter once and gathering the rounded BF16 results saved traffic on wide messages. | At 64 rows on four ranks the median slowest-rank replay fell from 114.7 to 94.4 µs. For [Nano's narrower messages](nemochonk_nano_plan.md#latency-collectives) at 32 rows and width 3,072, the second stage increased time from 47.95 to 52.47 µs. |
| NemoChonk Flash | [Overlap mixer transfers with shortcut experts](nemochonk_plan.md#collectives-and-compute) and increase idle chunks from 2,048 to 4,096 | The shortcut could run independently. Separate readiness events also let the latent sum travel while the shared expert ran. Larger chunks amortized repeated work. | [Four-node cold prefill](model_cards/NemoChonk-Flash-422B-A24B-Preview.md#cold-prefill) fell from 19.248 to 13.677 s at 32K. The combined result includes distributed selection and draft screening. The isolated overlap gain is unknown. |
| NemoChonk Flash and Nano | [Pair bulk segments across rails](nemochonk_plan.md#collectives-and-compute) | The next segment could stage in one half of the buffer while the network drained sends from the other half. | With the same 16-stripe window, switching [Nano on four ranks](nemochonk_nano_plan.md#communication-and-overlap-in-serving) back to single segments increased cold prefill time by 1.5–1.8% across 8K, 33K and 66K. |

Check the last reader of each staging buffer on every lane, the join before
consumption, rank order and rounding. Exercise transitions between 16-bit
and 32-bit IDs and verify that the intended path actually ran.

### Trace a collective wait back to the late rank

Compare work between collectives on each rank's clock. The rank waiting
longest can be the first to finish its own work.

| Model family | Change | Why it helped | Measured effect |
|---|---|---|---|
| DeepSeek 1214 | [Prefetch only the pending tokens' Engram pages during the previous draft](experiments/flash-1214-decode.md#separating-compute-from-waits) | After idle periods the first NVMe read delayed three senders. Early requests hid the delay while the gather still read every live row. | On four ranks at 33 rows the first Engram reduction fell from 7.55 to 0.30 ms. Across three wide shapes, waits over 4 ms fell from 55 of 55 to 1 of 54. |
| Ergo EXL3 | [Compare runs with and without proactive host memory compaction](experiments/ergo-decode-profile.md#proactive-memory-compaction) | All 23 large local delays in 444 traced steps overlapped scans. Peers spent the extra time inside collectives. | In a [reversed comparison](experiments/ergo-decode-profile.md#reversing-the-comparison-on-the-regular-binary), four-rank C4 chat rose from 67.88 to 70.06 engine decode tokens/s with scans off. C2 JSON barely changed. |

For file-backed gathers, measure device reads with the model and KV pool
resident. A cold KV cache can coexist with a warm OS page cache. The
[DeepSeek 1214 EXL3 loader](deepseek_v41_avifenesh_plan.md#two-spark-engram-prefill)
groups rows by 4 KiB page, reuses resident scales and overlaps bounded
asynchronous reads with earlier layers. Compare bytes with the mapped path
for duplicate rows, short pages and injected failures.

### Measure drafting costs and scheduler decisions

At the same maximum depth, compare fixed drafts, adaptive verification
alone and adaptive generation plus verification. Count proposals generated,
rows verified, tokens committed and elapsed time. Include the next draft,
allow depth to recover and replay a burst followed by a fresh C1 request.

| Model family | Change | Why it helped | Measured effect |
|---|---|---|---|
| Hy4.1-flash DFly | [Run the gate alongside the draft attention gather](hy41_projection.md#use-the-draft-attention-exchange-to-compute-the-gate) | The five draft layers can reuse the target's streams once verification joins them. Each rank supplies 400 complete channels and can start reading the next gate during a fold. | With narrow products and prefetch, local depth-three replay at one request and a simulated 20 µs per collective fell from 3.172 to 2.813 ms. |
| Hy4.1-flash DFly | [Gather the fusion and correction columns](hy41_flash_text.md#four-way-column-gather) | Each output owner has the full input, preserving the dot and the order of the confidence and correction decisions. | At 4K, local C1 depth-three replay with no transfer time fell from 3.89 to 3.23 ms. A graph needs four extra 6,144-byte gathers per request for this depth. |
| Hy4.1-flash DFly | [Apply the recurrent correction before selecting a winner](hy41_flash_text.md#dfly-selection-and-cost) | An exact rescore of shortlisted blocks cannot recover a token promoted outside the list. Splitting the correction scan occupied more blocks while retaining every candidate. | On a synthetic 30,208-row shard the scan fell from 16.93 to 5.95 µs per slot. Screening and rescoring took 445 µs against a 799 µs full BF16 head at three rows, but 2,121 against 794 µs at 24 rows. |
| Muse Glimmer 1.5 NVFP4 | [Stream the two-bit draft screen in 256-column tiles](muse_glimmer_plan.md#profiling-the-serving-graph) | Staging whole activations limited each launch to four rows. Streaming let up to 32 rows share each read of the codes. | On one rank the 64-row screen fell from 25.89 to 2.94 ms. The median pass including the target and next draft fell from 155.32 to 131.14 ms. |
| Ergo EXL3 | [Restore the single-request rate after a burst](experiments/ergo-decode-profile.md#how-much-verification-is-useful) | The batch rate made useful verification rows look too expensive. Restoring the previous rate for a fresh request let it verify more rows per pass. | On the first chat after eight math clients, 255 decode tokens took 128 passes instead of 143 despite target rows rising from 339 to 378. Decode time fell from 8,457 to 8,033 ms. |
| DeepSeek 1214 EXL3 | [Vary the next proposal width as well as verification depth](deepseek_v41_avifenesh_plan.md#adaptive-proposal-width-on-two-sparks) | Verifying fewer positions alone still paid for the full draft. Varying generation let the next draft shrink and grow with the request. | With a seven-position limit on two Sparks, 5,612 single-client decode tokens took 1,765 passes instead of 1,799. Only 13 of 20 prompts improved. Check elapsed time separately. |
| NemoChonk Nano | [Screen draft candidates, rescore exactly and retain fixed depth three](nemochonk_nano_plan.md#drafting-controls) | Screening saved full-head work with similar acceptance. Adaptive drafts saved time per busy pass but committed fewer tokens per request step. | One-node C1 passes averaged 59.31 ms with the full head and 48.33 ms with screening on prose and JSON. Adaptive C8 time savings of 1.3–1.8% were smaller than the 5.2% variation in short repeats. |

Keep full target scoring. Test a concurrent decoder as well as isolated
prefill. In [NemoChonk Nano mixed serving](nemochonk_nano_plan.md#mixed-serving),
faster prefill led the four-rank scheduler to start the next cold request
at 4,096 tokens per tick instead of 2,048. Prefill finished sooner, but the
longest observed stream gap reached 831 ms across two trials, up from
482 ms in the controls. Log chunk sizes and replay with a fixed chunk to
isolate the kernel effect. Two trials cannot establish tail latency.

## Decide whether to keep the change

Alternate control and candidate on the same hardware. Compare paired
medians, spread and outliers at fixed work, then repeat with the actual
scheduler and held-out prompts at deployment capacity. Check intermediate
values, greedy transcripts, sampled behavior where applicable, operation
streams and memory alongside performance. Equal rank logs alone establish
neither numerical agreement nor isolation.

When a change to floating-point arithmetic alters greedy output, inspect
the first differing token and its logit margin on the common prefix.
Follow the [numerical checks](numerics.md). For an ambiguous result,
teacher-force identical inputs through the control, candidate and a version
that evaluates the changed operation in higher precision on the same weights.
Join the vocabulary shards before normalization. Compare top-1 agreement
and full-vocabulary KL from the reference to each path, then measure accuracy
and loss against known next tokens separately. Top-five API scores cannot
establish full KL. Estimate uncertainty by resampling paired prompts.

In the [Avifenesh check](deepseek_v41_avifenesh_plan.md#two-spark-numerical-check),
five of 16 short continuations diverged. Across 2,560 fixed positions,
agreement with FP64 attention rose from 2,504 to 2,508. The intervals for
changes in KL and next-token loss included zero. Check whether the intervals
also allow a material regression before drawing a conclusion. This test
isolates arithmetic within one checkpoint. Keep exact checks for layout,
I/O and greedy speculation against the plain target.

For each proposal record **prediction, measurement, correctness result,
decision and remaining cost**. If an effect falls inside baseline variation,
repeat enough to resolve it or keep the simpler control. Quantify tradeoffs
across classes, world sizes and prefill. Reprofile the integrated changes.
If a site accounts for fraction `f` of exposed time at fixed work, deleting
it entirely can give at most `1 / (1 - f)` speedup under that model. Revisit
the bound when an optimization changes the amount of work per token.

Finish when the dominant costs have measured limits or justified constraints
and no remaining hypothesis predicts a material gain above the observed
variation. State uncertainties and unresolved costs. A high utilization
counter alone cannot establish saturation.

### Review the evidence before a campaign

Use the dated plan to summarize the evidence for each optimization family
and workload. Link to existing measurements where possible. One entry can
cover several world sizes if they share the same limiting resource.

| Family and workload | Evidence and noise | Decision | Remaining opportunity or constraint |
|---|---|---|---|
| [NemoChonk Nano](nemochonk_nano_plan.md#first-integrated-prefill-check), expert and embedding reads on one, two and four ranks | After startup every rank recorded zero additional storage reads and major faults through warmup, decode and cold prefill. | Keep the resident path. | No demand I/O to hide in this run. Recheck if placement or memory pressure changes. |

An untested idea needs a reason tied to the model, a time bound, or a
specific blocker. Resolve any material, testable gaps before running the
campaign. Revisit affected decisions if a subsequent change moves the
bottleneck, changes the selected path or alters a deployment default.

## Confirm the shipped result

Before a long campaign, exercise each class at its actual output cap and
endpoint on each world. Compare prompt hashes and inspect truncated replies
in plain mode and during speculation where supported. The
[Avifenesh code task](benchmarks.md#workload-and-timing)
hit the cap mid-definition only on four ranks. Using the existing Python
completion format on both worlds preserved the task, cap and output check.

Run the [correctness gates](adding_a_model.md#8-validation-before-opening-the-pr).
Short probes and profiler runs are development evidence. For published
rows follow the [benchmark method](benchmarks.md#workload-and-timing) with
`python3 scripts/serve_campaign.py run --config "$cfg" --out "$fresh_dir"`
once per final template with all applicable phases and mode controls in
that command. Use a clean recorded revision and release binary without
profiling. Keep the shipped defaults and all five classes at C1/C2/C4/C8
plus C16 for 16 slots, three repeats at 256 tokens. Measure three distinct
cold prompts each at roughly 512, 2K, 8K and 32K where supported. Check the
first cold request and two repeats at every applicable context bucket.
Select phases explicitly when needed. The quality phase runs generated
code and requires isolation. Review `summarize`, `rows`, receipts,
cache counters and every launch's checks, including plain and mode controls.
Fix exposed defects before repeating affected campaigns. Report decode by
concurrency, cold prefill in seconds and wall throughput only in the
service-level table. Preserve the initial production state and restore it
once after the last run.
