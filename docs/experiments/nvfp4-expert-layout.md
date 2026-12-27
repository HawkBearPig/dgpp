# NVFP4 expert weight order on GB10

## Decision

Qwen3.8-Flash-Next now uses a warp's load order for its resident
NVFP4 routed weights on one and two Sparks. The layout depends on
the activation format, projection dimensions and supported readers.
It can be shared by models with those same constraints. Keep the
existing GLM layouts until whole-model measurements support a change.

The first experiment below used synthetic experts with deployed
dimensions. It excludes attention, routing, separate shared experts,
communication and drafting. The serving checks and the Qwen4
investigation follow it separately. All experiments ran on GB10
on 2026-12-27.

## Match storage to the reader

Hy4.1-flash uses 4-bit activations as well as 4-bit weights for the
routed projections. Its short decode kernel and its wide prefill
kernel both consume the 64 by 128 tile order described in
[the port notes](../hy41_nvfp4_plan.md#packing-the-routed-weights).
The shared implementation lives in `src/kernels/moe_w4a4.cu`.
The in-place packer stages 64 rows in shared memory. Its current
48 KiB limit supports a maximum input width of 1,536.

Qwen's `SharedExpertMoeLayer` delegates the routed experts to
`MoeLayer::enqueue_decode_f32`. GLM uses `MoeLayer::enqueue_decode`.
The NVFP4 paths evaluated here use BF16 activations. They share
`src/kernels/fp4_gemv.cuh` through the slot kernels in `moe.cu` and
the pair kernels in `moe_mxfp4.cu`. A pair can reuse the weights
and their expansion across two positions assigned to one expert.
GLM-4.7 includes its NVFP4 shared expert in the slot kernels.
GLM-5.3-Flash has a separate FP8 shared expert for these widths.

One lane loads 32 codes and two block scales at a time. Let `L` be
`Geom<K>::lanes_per_row` and `R = 32 / L`. For a row and a 32-code
chunk within that row, the index in each plane is

```text
tile = row / R
index = tile * (R * K / 32) + (chunk / L) * 32 + (row % R) * L + chunk % L
code_byte = 16 * index
scale_byte = 2 * index
```

Division is integer division. Each load instruction now reads a
consecutive range across the warp. At `L = 32` the formula is the
original order. This already holds for gate/up at widths 3,072,
4,096 and 5,120. At Qwen3.8's width of 2,560 a warp spans two rows,
so gate/up can also benefit. The mapping preserves the lane
accumulation order, reductions, global scales and activation rounding.
It preserves the byte range of the persistent down kernel's
next-tile prefetch. It requires complete groups of `R` rows.

## Isolated NVFP4 measurements

The harness kept the production slot and pair kernel bodies and
specialized only the addresses used by `issue_pass`,
`issue_pass_pair` and `load_chunk_scale`. The four conditions used
the original order, packed codes alone, packed scales alone and both.
The final activation and FP32 output buffers matched the original
order bit for bit. Each row used different expert IDs except for
the indicated number of experts reused by all positions. These two
patterns bound the tested scenarios, without estimating how often
either occurs in a real conversation.

Swapping the two allocations reversed several apparent wins, especially
on GLM. The control copied every condition into the **same addresses**
for codes, scales and view table. Each trial copied the planes,
replayed an untimed CUDA graph and timed the next graph with CUDA
events. Each graph executed eight independent weight banks. Layout
order was shuffled within each round. Each of three processes dropped
four warm-up rounds and kept nineteen timed rounds. Values are
medians of the process medians in microseconds per gate/up through
down evaluation. The comparison uses both packed planes.

| Model | Sparks | Verify rows | Local intermediate | Distinct routes, original → packed | Three experts reused, original → packed |
|---|---:|---:|---:|---:|---:|
| Qwen3.8-Flash-Next | 2 | 5 | 320 | 313.44 → 297.69 | 248.33 → 238.69 |
| Qwen3.8-Flash-Next | 2 | 2 | 320 | 129.38 → 121.18 | 110.05 → 103.91 |
| Qwen3.8-Flash-Next | 1 | 3 | 640 | 366.76 → 353.50 | 295.65 → 286.06 |
| Qwen3.5-122B | 4 | 3 | 256 | 144.84 → 139.62 | 109.54 → 107.24 |
| Qwen3.5-122B | 2 | 3 | 512 | 275.58 → 275.32 | 216.16 → 216.08 |
| Qwen3.5-122B | 1 | 3 | 1,024 | 587.35 → 587.11 | 466.40 → 464.54 |
| GLM-5.3-Flash | 4 | 3 | 512 | 359.78 → 358.26 | 276.66 → 275.94 |
| GLM-5.3-Flash | 2 | 3 | 1,024 | 732.73 → 727.14 | 570.21 → 564.46 |
| GLM-4.7 | 4 | 2 | 384 | 249.10 → 248.56 | 205.79 → 205.67 |

On two Sparks, five Qwen3.8 rows with distinct routes took 302.95 µs
with codes alone and 307.43 µs with scales alone. With three experts
reused the figures were 243.43 and 243.76 µs. Both planes contributed.
For four-Spark Qwen3.5, codes alone gave 139.36 and 106.72 µs. Leave
scales in their original order for the first integration of that shape.
The two-Spark GLM-5.3-Flash case with distinct routes changed sign
between processes. There is little evidence for a blanket change.

Source base `c50f93082a34bd4072358d8bce0f23c11fdf00c3`, local kernel
probe built for `sm_121a`. The fixed-address executable SHA-256 was
`35be8d9c891f7542799a9c0353317ff455467305cdb48cf84d04cae65cf39f5f`.

## Qwen3.8-Flash-Next integration

The target has 512 experts, 10 selected per token, hidden width 2,560
and local intermediate width 640 or 320. Each warp reads five groups
of 32 chunks. A thread block stages the 160 original chunks and their
scales in registers, synchronizes, then writes them back in load order.
There is no second resident weight allocation or change to the checkpoint
or persistent cache format.

`QwenModel::graph_prepare` converts the resident target once after
load or restore, before any graph capture. The routed layer recognizes
converted tables by their live first payload pointer. The draft can
rebind the same layer to a different raw table. Separate shared experts,
the host prefill reference and the optional W4A4 configuration keep
their original formats. No deployment setting is needed.

Both the single-slot and paired readers use the same mapping in
`fp4_gemv.cuh`. Multi-row verification uses pairs on both world
sizes. The wide one-Spark projection retains its evict-first policy.
The narrower two-Spark reader uses ordinary loads. The register
and shared-memory grouped MMA kernels read the same weight allocation
during prefill. They preserve the original accumulation order. Wide
gate/up prefill follows the next 128-byte line through the packed strip
boundaries. Down processes adjacent 64-row segments of a long expert
on separate blocks using the register kernel. At width 320 the entire
warp reads sixteen rows of two chunks per instruction. At width 640 it
reads eight rows of four chunks. The MMA shuffles select those lanes
directly.

The CUDA regression compares every output bit with the original order
on both widths. It covers eager execution and captured graph replay
at 1, 2, 4, 5, 10, 15 and 20 rows, grouped prefill at 8, 32, 64 and 160 rows,
mixed prefill with two decode rows, repeated preparation, and rebinding
a raw table between packed evaluations. CUDA memcheck and racecheck
reported no errors.

### Prefill investigation

The first version mapped the existing prefill instructions onto the
new addresses. That preserved values but scattered the narrow down
loads and dropped the wide gate/up kernel's line prefetch. Profiling
512 synthetic experts with the real layer geometry isolated the cost.
The table reports Nsight Systems median projection times in ms across
19 calls after five warm calls. The original order was timed again
beside each version. A row is one projection of one routed layer.

| Local width | Tokens | Projection | Original → first mapping | Original → revised mapping |
|---:|---:|---|---:|---:|
| 320 | 256 | Down | 1.362 → 1.816 | 1.383 → 1.150 |
| 320 | 4,096 | Gate | 1.943 → 2.518 | 1.954 → 1.889 |
| 320 | 4,096 | Up | 1.917 → 2.469 | 1.926 → 1.863 |
| 320 | 4,096 | Down | 3.344 → 3.355 | 3.336 → 3.139 |
| 640 | 4,096 | Gate | 3.388 → 4.480 | 3.399 → 3.215 |
| 640 | 4,096 | Up | 3.447 → 4.462 | 3.491 → 3.242 |
| 640 | 4,096 | Down | 4.518 → 4.944 | 4.544 → 4.342 |

Two controls determined the dispatch. At 4,096 tokens, restoring
lookahead brought the 640-wide gate to 3.19 ms, while applying the
register tile across the whole chain took 4.16 ms for gate. The same
register tile reduced down from 4.53 to 4.27 ms. The final version
keeps lookahead for wide gate/up and uses the register tiles for down.
All routed outputs at 64, 256, 512, 1,024, 2,048 and 4,096 tokens
matched bit for bit. The final isolated probe SHA-256 was
`793b21aac913c7756f93d28ad872d118d34db0713f1a26a4b2690a8b05801cd9`.

### Two-Spark decode investigation

The first packed version (binary SHA-256
`e12665e5ff31c302be9763ff5b6168006b7696ae9e70c8fdd43d44bdfc509d99`)
kept the separate slot kernels at width 320. Across 20 single-client
prompts it improved engine throughput from 85.06 to 85.81 tokens/s.
At four clients, the six schedule-matched groups described below
slowed from 143.29 to 141.11 tokens/s. All six slowed individually
despite identical drafts, outputs and schedules.

A graph-safe recorder wrote the ten selected IDs for every live
verification row and layer. The two ranks agreed across 9,696 layer
evaluations, including 6,624 at 20 rows. The final 35 five-row steps
came from a single-client request. At five rows, grouping occurrences
of each expert in pairs could share 26.71% of the loads. At 20 rows,
the fraction rose to 37.40%.

The following control used the captured IDs with synthetic weights.
Two weight banks alternated at fixed addresses. Each CUDA graph timed
96 layer evaluations including route ordering, both projections and
activation. The runs shuffled variant order within each round,
discarded four warm rounds and kept 17. Timing excludes weight
preparation and an untimed replay after each copy. Both activation
and FP32 down arrays matched bit for bit for all variants.
Values are median times in µs per evaluation. Five rows had three
processes, 20 rows had two. The intermediate widths each had one
process. The trace had only 48 ten-row layers, so that sample reused
each layer twice.

| Verify rows | Original slots | Packed slots | Original pairs | Packed pairs, evict first | Packed pairs, ordinary loads |
|---:|---:|---:|---:|---:|---:|
| 5 | 218.45 | 207.94 | 220.31 | 204.02 | 203.45 |
| 10 | 374.78 | 364.91 | 367.19 | 346.69 | 344.86 |
| 15 | 427.28 | 434.75 | 389.54 | 376.00 | 368.34 |
| 20 | 569.31 | 582.26 | 504.73 | 490.55 | 480.13 |

This reproduced the change of sign for the separate slot reader.
The paired kernel shares one weight fetch and expansion across two
positions, preserving the per-position dot product order. Ordinary
loads won at each width in this replay, so the two-Spark reader uses
those for packed pairs. The route recorder SHA-256 was
`d851903c971abb135c325f6e23be9f29efb36db870d41cc3db269bbf3164219d`
and the replay SHA-256 was
`fc859c7a34923ecd91783a9c7d307551f301d30142a6d6ce852d4589f794504c`.

### Serving comparison

These are engineering checks outside the benchmark campaign. Both
servers used the RadixArk Qwen3.8-Flash-Next NVFP4 checkpoint at
`7b719225242aacd3dbd3f9407468c2ee9a9d2594`. The standard one-Spark
template uses MTP depth two with two lookup positions. The two-Spark
template uses MTP depth four. Both captured five rows per request.
Both use the same BF16 KV settings as their shipped templates.

The source base was `c50f93082a34bd4072358d8bce0f23c11fdf00c3` with
local changes. Binary SHA-256 values

- Original `23d161bfec0f4a875d28f89e5165e4eacac74af78eaf03b3a8c852c20955f6bf`
- Packed and paired `cc0e70d8886bd1be7eff56b324d13790ad17b1550370755042e4f602562c7787`

Both ranks on two Sparks and the sole rank on one Spark ran the
specified binary, showed zero process swap throughout sampling and
shut down with identical rank operation streams. Cold context probes
computed every prompt token. The runs used the short, 8K and 32K
buckets of `scripts/serve_context_matrix.py`, with three 256-token
requests per bucket. The first request measures cold prefill. The
decode number is the median of the three engine rates. It excludes
prefill and queue time and counts tokens after the first.

| Sparks | Actual prompt tokens | Cold prefill s, original → packed | C1 engine tokens/s, original → packed |
|---:|---:|---:|---:|
| 1 | 80 | 0.252 → 0.213 | 78.53 → 79.04 |
| 1 | 7,718 | 5.630 → 5.422 | 52.35 → 52.74 |
| 1 | 32,302 | 19.598 → 18.352 | 53.38 → 53.83 |
| 2 | 80 | 0.167 → 0.177 | 122.64 → 124.44 |
| 2 | 7,718 | 3.812 → 3.751 | 81.86 → 83.06 |
| 2 | 32,302 | 13.597 → 13.476 | 86.35 → 87.73 |

A separate single-client workload streamed 128 tokens for prompts
8 through 11 from each of the five `serve_load` classes, greedily.
Each server generated 2,540 decode tokens after the first tokens.
The aggregate rate divides this count by the sum of engine decode
times. All 20 replies, step counts and draft counts by position matched
within each world. All nine context-probe replies and step counts also
matched. The interval resamples the 20 paired prompts 10,000 times.
It describes variation across those prompts within these launches.
The intervals do not account for server-to-server variation. A second
launch of the original binary after restoring the same cached weights
gave 56.56 and 85.05 tokens/s respectively on the 20 prompts. Its
replies and draft counts matched the first baseline.

| Sparks | C1 engine tokens/s, original → packed | Gain | Faster prompts | 95% paired interval | Steps | Accepted by position |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 56.98 → 57.55 | 0.99% | 20/20 | 0.89–1.08% | 821 | 626, 474, 361, 282 |
| 2 | 85.06 → 86.51 | 1.69% | 20/20 | 1.56–1.83% | 820 | 637, 472, 357, 284 |

### Controlling request grouping

Both original servers failed the greedy alone-versus-batched transcript
check. For the same prompt, the first change in the text was at character
173 on one Spark and 211 on two. Even across runs of one binary,
coincident arrivals can change prefill grouping. Both final deployments
passed this probe on the measured launch. For the separate C1/C4
timed load with unconstrained arrivals, two of 15 answers differed
in each world, both at C4. The three-trial median C4 rates went from
88.48 to 89.57 tokens/s on one Spark and 141.82 to 150.80 on two.
Differences in verified drafts and outputs complicate that comparison.

For the control, a separate request that generated only its first token
held the prefill engine while four requests queued in a known order.
Two sets of four 128-token greedy prompts (indices 0–3 and 1–4 of
`serve_load.PROMPTS`) each ran three times. Each measured group had a
single prefill, zero mixed steps and the same sequence of input slots.
The queueing request contributed no decode tokens or steps. On the
additional baseline launches the first group split during startup.
We repeated it after warmup and used the matching schedule. Rates below pool tokens and engine decode time across the six
matched groups. The split test admitted two prompts followed by two
more during their prefill, deliberately producing one mixed step.

| Sparks | Controlled C4 engine tokens/s, original → packed and paired | Gain |
|---:|---:|---:|
| 1 | 90.52 → 92.16 | 1.81% |
| 2 | 143.29 → 152.17 | 6.20% |

In each world all 24 grouped replies matched, as did the steps, active
slot histograms and attempted and accepted drafts by position. Splitting
the four requests changed three replies on each binary. The split
replies also matched between binaries. These checks hold the input
schedule fixed. They do not guarantee batch-invariant text for
arbitrary arrivals.

## Qwen4-35B-A3B

The shipped one- and two-Spark templates use FP8 experts. An FP8
lane reads 16 weights at a time. A warp already reads 512 consecutive
bytes from the 2,048-wide gate and up matrices. The down projection
also reads contiguous chunks at widths 512 and 256. A useful test for
gate and up is to put the eight warps' 512-byte chunks together at
each of four steps, a different transformation from NVFP4.

A diagnostic GPU kernel recorded the eight routed expert IDs per
position for all 40 target layers during greedy, single-client serving.
The run used one 128-token completion in each of five prompt classes,
with speculative decoding as shipped. Both ranks of the two-Spark run
recorded identical IDs. Trace counts match the scheduler replay counts
with no padding or mixed steps. The recorder was excluded from timing.

| Sparks | Rows per step | Steps | Layer evaluations | Repeated selections | Pairs as a share of selections |
|---|---:|---:|---:|---:|---:|
| 1 | 3 | 269 | 10,760 | 32.77% | 23.57% |
| 2 | 4 | 230 | 9,200 | 39.73% | 28.66% |

Count selections per expert within a single layer evaluation. For a
count of `c`, there are `c - 1` repeated selections and `floor(c / 2)`
pairs. One pair can share one explicit weight load and expansion.
These counts alone cannot predict off-chip traffic or elapsed time.

Replay used the real IDs with synthetic FP8 weights, varying scales and
activation rows. Gate/up outputs after SwiGLU and FP32 down results
matched the stock kernel bit for bit on all 19,960 evaluations. Timing
used 160 evenly spaced evaluations per world with two alternating weight
banks, fixed data addresses, one warm replay before each timed graph and
randomized variant order. Each of three processes discarded four rounds
and kept 17. Values are medians of process medians in µs per layer for
slot ordering, gate/up, SwiGLU and down. The raw control uses the same
specialized gate/up kernel as the reordered test. Pairing includes the
cost of constructing the pairs and reuses weights in both projections.

| Sparks | Shipped kernels | Raw control | Group eight warps | Pair only | Pair and group |
|---|---:|---:|---:|---:|---:|
| 1 | 219.01 | 218.77 | 218.88 | 215.46 | 215.80 |
| 2 | 139.15 | 139.81 | 139.14 | 135.96 | 137.31 |

Reordering alone gave little repeatable improvement. Pairing with the
original storage reduced time in all six processes, by 1.52–1.84% on
one Spark and 1.55–2.87% on two. The combination was slower than
pairing alone on five of the six runs.

A second control still sorted the slots but gave the production gate/up
and down kernels the original token order. On one Spark, expert order
reduced time by 3.15–3.32% in three runs. On two Sparks the sign
changed across runs, from a 2.32% increase to a 3.42% reduction.
The current order already accounts for some of the reuse on one Spark.
The pairing
variant in this second control beat the original kernel in all three
one-Spark runs and two of three two-Spark runs. The small two-Spark
margin is sensitive to the run. This experiment measures the effect
of ordering on elapsed time.
Quantifying L2 hits or DRAM reads requires counter measurements.

### Qwen4 NVFP4 shape probe

The separate RadixArk NVFP4 format uses 16-weight groups. The
2,048-wide projections have **four** chunks per lane, so the groups
contain 128 chunks. The one- and two-Spark down widths are 512 and
256. Applying the fixed-address NVFP4 methodology above gives the
following results with both planes reordered.

| Sparks | Rows | Distinct routes, µs | Three common experts, µs |
|---|---:|---:|---:|
| 1 | 3 | 185.78 → 183.27 | 142.95 → 140.77 |
| 2 | 4 | 130.80 → 124.64 | 96.48 → 93.01 |

The two-Spark NVFP4 shape merits a serving test if a deployment is
added. This probe used synthetic routes and projections. The Qwen4
FP8 deployments remain unchanged.

Diagnostic binary SHA-256 values

- Route capture `e32587eea0a4562aab2765dc7b86cb9d545653d5242a448d60f0a1003fd12f40`
- FP8 replay `cc9437026467de62bb6a36fd95d03c5e962030721e8ec24edff1f949f805f92f`
- Slot order control `913d99105a25455a19c42e024849045ade3b32d7fd40fcc07b6e0ff4d8475186`
- NVFP4 probe `abbe4431afbc0c2ff5898aaa56b913a2ea084577b69010aeb1df83dc553a1e79`
