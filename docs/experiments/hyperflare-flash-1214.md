# DeepSeek V4.1 Flash 1214 decode on four GB10 nodes

We compared [NVIDIA Hyperflare](https://github.com/NVIDIA/hyperflare-inference)
and DGPP on 2026-12-16. The largest gap appeared as concurrency rose.
At eight clients, DGPP's initial coding rate during simultaneous decode was
178.4 tokens/s against Hyperflare's reported 286.1. At that acceptance
rate, reaching 286.1 would require shortening a step from 116 to 73 ms.
The [four-node follow-up](#four-node-follow-up) covers expert reuse,
verification graphs and the two engines' RoCE paths. The [final comparison](#repeating-the-client-comparison)
puts eight-client coding at 194.5 tokens/s during simultaneous decode.

## Which numbers apply

The [1214 package overview](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1214-FLARE)
lists 473–480 tokens/s for one request on four RTX PRO 6000 GPUs. For
four DGX Sparks, use Local Inference Lab's [GB10 TP4 measurements](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1214-FLARE/blob/d1623077f5e4a9fc52e47e0982617545183dcca8/README.md#L139)
with switched dual-rail 200 Gb/s RoCE. Its 222.1 tokens/s is a one-second
peak in a long Tetris generation. Its separate zero-swap, single-request
runs sustained 74.0, 74.4 and 76.6 tokens/s at 8K, 32K and 128K input
tokens respectively. Hyperflare was not run on our cluster.

The GB10 card identifies [source revision 8108c1f4](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe).
DGPP used [1589ebaa](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522).
Comparing the upstream tree entries found only a README change. All 48
shard object IDs match. The [prepared Hyperflare package](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1214-FLARE/blob/d1623077f5e4a9fc52e47e0982617545183dcca8/README.md#L186)
uses different kernels and representations, including compact W4A8
expert decode, compressed expert scales, a BF16 target head, an NVFP4
draft head and an FP8 Markov head. Matching source weights alone does
not establish numerical equivalence.

## What the clocks measure

The [DGPP campaign](../benchmarks.md#workload-and-timing) measures the
engine's decode steps across the run, including steps as the batch drains.
The six-slot [December 15 baseline](../model_cards/DeepSeek-V4.1-Flash-1214.md#four-node-performance)
for code yielded 102.8, 127.7, 158.9 and 161.4 aggregate decode tokens/s at
one, two, four and eight clients. These are medians of three greedy runs
with 256 output tokens per request. Eight clients shared six active slots.

Hyperflare's [four-domain sweep](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1214-FLARE/blob/d1623077f5e4a9fc52e47e0982617545183dcca8/README.md#L154) uses Astrolabe Standard
at temperature 1, seed 42 and automatic thinking with a 64-token budget.
[Astrolabe's overlap rate](https://github.com/original-el8/astrolabe/blob/8d65c0030189ebf16fc994e03cd29f20d781d05a/src/suites/decode.rs#L554-L589) counts
streamed output after the last request starts generating until the first
finishes. It excludes the drain. The sweep used 22 GiB of Engram cache
per rank and reported 1.85–2.47 GiB paged out during startup. The
zero-swap long-context run above used 16 GiB.

### Diagnostic setup

We exercised DGPP `c871d60b78c6611d98219cd9c05cd5c997d125c6` on four
GB10 nodes. Both boots used binary SHA-256
`6f348b37397231528ce07f93d6d21a5b72591a3c264652142983b472c03207cd`.
All four ranks had zero process swap before and after load testing and
matching operation streams within each boot. The first boot used the
[six-slot template](https://github.com/HawkBearPig/dgpp/blob/c871d60b78c6611d98219cd9c05cd5c997d125c6/deploy/cluster_deepseek-v4.1-flash-1214_mxfp4-fp8_w4.example.json).
The second changed only `engine.max_concurrency` to 8 and
`engine.mtp_schedule_options` to 4. Each cell is one diagnostic sample
outside the benchmark campaign. Both used two RoCE lanes per peer,
local Engram files and 128 sampling candidates per rank.

We used [Astrolabe's prompt bodies and topics](https://github.com/original-el8/astrolabe/blob/8d65c0030189ebf16fc994e03cd29f20d781d05a/src/prompts.rs#L89-L160)
with local case IDs and request seeds, temperature and top-p 1, thinking
off and the [Standard token limits](https://github.com/original-el8/astrolabe/blob/8d65c0030189ebf16fc994e03cd29f20d781d05a/src/cli.rs#L364-L381)
of 2,025 output tokens at one client and 777 each otherwise. Prompts
and seeds matched between DGPP boots. Differences in thinking, client
implementation, prepared weights and test environments limit direct
comparisons with published rates.

### Engine decode across each burst

Aggregate tokens/s use the change in generated tokens less one prefill
token per request, divided by decode step time. A dash means unmeasured.

| Domain | 1 client | 2 | 4 | 6 | 8 | 8 with eight slots |
|---|---:|---:|---:|---:|---:|---:|
| Prose | 62.7 | 85.2 | 119.4 | 137.1 | 117.7 | 151.5 |
| Business | 77.2 | 103.5 | 135.4 | — | — | 166.5 |
| STEM | 85.6 | 114.9 | 150.5 | — | — | 174.2 |
| Coding | 95.8 | 126.5 | 160.1 | 179.2 | 164.9 | 177.0 |

### Client overlap comparison

Each pair is **DGPP estimate / [Hyperflare reported](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1214-FLARE/blob/d1623077f5e4a9fc52e47e0982617545183dcca8/README.md#L166)** in aggregate
tokens/s while all requests are decoding. DGPP uses the original six-slot settings
at one, two and four clients and the eight-slot experiment at eight.
The six-slot runs never had all eight clients decoding at once. We
weighted streamed updates by tokens per update and used exact output
counts less one for a single request. DGPP has no measurement here at
16 or 32 clients.

| Domain | 1 client | 2 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|---:|
| Prose | 62.6 / 66.5 | 86.6 / 97.2 | 122.0 / 144.5 | 154.8 / 203.6 | — / 292.5 | — / 402.1 |
| Business | 77.2 / 85.2 | 111.4 / 129.0 | 139.1 / 168.4 | 170.9 / 245.7 | — / 346.5 | — / 488.9 |
| STEM | 85.6 / 97.7 | 116.1 / 137.1 | 156.3 / 213.1 | 179.9 / 288.3 | — / 378.9 | — / 578.9 |
| Coding | 95.7 / 109.6 | 126.9 / 152.9 | 165.6 / 211.6 | 178.4 / 286.1 | — / 386.3 | — / 569.3 |

## What limits coding throughput

Eight slots increased average live requests per step from 4.27 to 7.08
in the eight-client coding burst. Padding fell from 575/7,271 to
179/6,642 verification rows. For prose it fell from 1,720/8,711 to
126/6,629. The engine gains were 7.3% for coding and 28.7% for prose.
At six clients coding dropped 3.4%, and at one it dropped 2.1%.
Both settings changed together. All ten common greedy coding controls
(four and six clients) matched in text. The sampled transcripts differed
with the same seeds across schedules. [Speculative sampling](../mtp.md#execution-and-correctness)
can consume different random draws. These samples cannot establish a
general speedup or equal output quality.

For the following calculation we read engine counters inside the overlap
window, trimming 350 ms from each end and checking that every step served
all clients with no prefill. Each live request gets one new token plus the
length of its accepted draft prefix per step. Aggregate rate is
`1000 × active requests × mean commits per request per step / step ms`.

| Coding | Steps | Verify rows/step | Commits/request/step | Step ms | Engine tokens/s in window | Step ms needed at same commits | Commits needed at same step time |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 client | 541 | 4.19 | 3.52 | 37.02 | 95.2 | 32.16 | 4.06 |
| 4 clients | 211 | 12.91 | 3.00 | 72.02 | 166.5 | 56.69 | 3.81 |
| 8 clients, eight slots | 222 | 21.73 | 2.61 | 115.96 | 179.7 | 72.85 | 4.15 |

The last two columns use the published overlap rates as engineering
targets. They vary one factor at a time. With all clients active, doubling
from four to eight added about 8% throughput. Each step took 61% longer
while tokens committed per request per step fell by 13%. The eight-slot
configuration also delivered 166.2 engine tokens/s at four clients in
this window, within 0.3% of the six-slot result.

### Where to spend the kernel effort

We re-examined the [rank 0 Nsight trace](../model_cards/DeepSeek-V4.1-Flash-1214.md#where-decode-time-goes)
from `47149cbe` (binary SHA-256 prefix `2bde17c1698bc3fa`). This is
a separate greedy workload. Within each interval between consecutive
`publish_seq_kernel` starts, the position setup for target verification
separates three draft MoE layers from 40 target layers. The routed columns
sum the MXFP4 gate/up with SwiGLU and down kernels. All times are mean
milliseconds per step. Different CUDA streams overlap.

| Workload | Steps | Whole step | Target routed | Draft routed | Draft vocabulary projection | All-reduce writes incl. wait |
|---|---:|---:|---:|---:|---:|---:|
| Prose, 1 client | 77 | 30.63 | 11.79 | 0.66 | 1.02 | 3.04 |
| Coding, 1 client | 38 | 37.85 | 17.58 | 0.68 | 1.02 | 4.09 |
| Coding, 6 clients | 40 | 114.14 | 70.53 | 2.97 | 1.06 | 13.76 |

In six-client coding, target expert kernel time alone was 62% of the
step duration. Comparing 21-row steps (20 observations) with 26-row
steps (nine), whole steps averaged 107.47 and 125.81 ms. The target
expert kernels grew from 66.15 to 78.09 ms. That accounts for about
12 of the 18 additional milliseconds. The draft head stayed near 1 ms
across workloads. A faster draft head by itself has limited leverage.

## Design comparison

### Routed experts

[DGPP's MoE layer](../../src/models/moe_layer.cpp) already sorted routes.
The six-slot build passed equal-expert run lengths to EXL3, while its [MXFP4 kernels](../../src/kernels/moe.cu)
processed one routed token/expert pair at a time. Hyperflare's pinned
[FlashInfer implementation](https://github.com/local-inference-lab/flashinfer/blob/03328b4a663864ef233962fa633f28043ef5acdd/flashinfer/experimental/b12x/moe/_shared/kernels/w4a8_compact_projection.py#L1174-L1195)
can pack up to eight pairs for an expert into a tensor-core tile.
[Eligibility depends on shape and SM count](https://github.com/local-inference-lab/flashinfer/blob/03328b4a663864ef233962fa633f28043ef5acdd/flashinfer/experimental/b12x/moe/_shared/kernels/w4a8_compact_micro.py#L48-L79).
The package identifies W4A8 compact decode. We have no per-layer trace
of its dispatch decisions.

DGPP can reuse the loads without changing activation precision. The
[paired path](../../src/kernels/moe_mxfp4.cu) keeps the existing FP32
accumulation order, BF16 rounding and per-slot stores. W4A8 would
quantize the decoder's input activations and requires a separate
quality comparison. With 16 bytes of weights and one scale byte per 32
MXFP4 values, even eliminating all scale bytes would save only 5.9%
of raw weight traffic.

### Scheduling by graph time and proposal depth

[Hyperflare's scheduler](https://github.com/NVIDIA/hyperflare-inference/blob/15547d84c9c1b04e965df2614c223a0ed7325a37/helios/src/scheduler/rounds.rs#L904-L1031)
scores candidate groups and prefix lengths using [measured shape costs](https://github.com/NVIDIA/hyperflare-inference/blob/15547d84c9c1b04e965df2614c223a0ed7325a37/helios/src/scheduler/cost.rs#L19-L77).
The [1214 recipe](https://github.com/local-inference-lab/hyperflare-recipes/blob/58c86ad8f931b2b603a00323cc8a009b7f67c981/hyperflare_recipes/recipes/deepseek41/bootstrap.py#L498-L581)
prepares proposal and verification shapes with configurable draft depths.
[DGPP's scheduler](../../src/engine/verify_schedule.hpp) already ranks
per-request prefix survival. It estimates step cost as
`31.1 + 5.2 × rows` ms and updates a throughput estimate from commits
and modeled time. Its [DSpark walk](../../src/models/dsv41/model.cpp)
still computes the full five-position draft block for participating
requests even when verification selects a shorter prefix.

* Fit a table by active batch family, packed row count, proposal depth
  and context bucket. Compare expected committed tokens divided by
  measured time across feasible shapes, including the next larger
  packed total. In the six-client trace, the mean difference between
  21 and 26 rows was
  18.34 ms versus 26 ms in the linear model. Verify across repeated
  runs. A shared, versioned table keeps rank decisions deterministic.
* Calibrate acceptance by position on held-out prompts, including
  occasional forced-depth probes to measure prefixes currently skipped.
  At four clients, 109 of 114 offered fifth drafts succeeded during
  steady coding, but only 114 of 844 request steps offered one. That
  selection bias prevents extrapolating the acceptance rate to all rows.
  Compare the current argmax proposals against sampled proposals with
  exact ratio verification, keeping scheduling enabled via
  `engine.mtp_draft=sampled` and `engine.mtp_schedule_drawn=true`.
  Hyperflare's [Markov implementation](https://github.com/local-inference-lab/hyperflare-recipes/blob/58c86ad8f931b2b603a00323cc8a009b7f67c981/hyperflare_recipes/components/markov_sampling.py#L4-L16)
  supports full-distribution draws.
The [Hyperflare recipe](https://github.com/local-inference-lab/hyperflare-recipes/blob/58c86ad8f931b2b603a00323cc8a009b7f67c981/hyperflare_recipes/recipes/deepseek41/recipe.py#L726-L739)
permits seven drafts. The [checkpoint config](../../src/models/dsv41/config.cpp)
supplies a five-position block. The wider prototype also enlarged the
device picker's buffers for the pending token plus seven drafts.

The steady coding windows accepted the fifth draft on 146/541, 109/844
and 61/1,776 request steps at one, four and eight clients. Keeping the
first five decisions fixed and granting two free successful extensions
to every such step would add at most 0.54, 0.26 and 0.07 tokens per
request per step respectively. At eight clients that would move 2.61
to 2.67 versus the 4.15 needed at constant latency. In single-client
prose, zero of 1,035 steps reached five accepted drafts. Shorter
proposal graphs are worth testing there.

### Eight active slots

The original [graph engine](../../src/engine/graph_engine.hpp) reserved
two bus IDs per fixed or mixed shape even when both replay parities
shared one executable. Six slots used 241 of [256 IDs](../../src/net/bus_kernel.hpp).
Eight slots with six batch families and all six depth options would
have needed `2 × (8 + 2 × 6) × 6 + 64 = 304`. The first eight-slot
diagnostic captured depths 0, 2, 3 and 5 and used 224 IDs.

[Allocating by executable count](../../src/engine/verify_schedule.hpp)
now uses `(8 + 2 × 6) × 6 + 64 = 184` for eight slots and all six
options. The two event parities still protect the lifetime of in-flight
requests. Graphs with two separate executables keep both IDs.

Further scaling has two constraints.

* Scheduled verification chooses the family by the highest occupied
  physical slot. Compact active requests for replay and map back to
  their original slots for [state and rollback](../../src/engine/session_model.hpp),
  Engram lookup, draft feeds and sampling. The existing compact-batch
  switch excludes scheduled verification. Test holes after cancellation,
  immediate slot reuse, mixed prefill and rejection at a page boundary.
* For 16 and 32 requests, budget packed verification rows independently
  of active slots. The five-draft totals currently end at 40 extra rows.
  The [picker](../../src/kernels/pick.hpp) has fixed limits of 16
  requests and 96 rows. Revisit those buffers, row masks, graph counts
  and per-rank memory before attempting 32.

## Four-node follow-up

### Transport and rank skew

The [Hyperflare recipe's PCIe mHC fusion](https://github.com/local-inference-lab/hyperflare-recipes/blob/58c86ad8f931b2b603a00323cc8a009b7f67c981/hyperflare_recipes/components/mhc_overlap.py#L29-L53)
requires direct access to a single-channel PCIe peer buffer. Its runtime
check applies to this fusion only. Hyperflare also has a dedicated
[one-shot RoCE all-reduce](https://github.com/NVIDIA/hyperflare-inference/blob/15547d84c9c1b04e965df2614c223a0ed7325a37/ignition/components/roce/_oneshot_cute.py#L8-L31)
and [size-based selection of a two-shot operation](https://github.com/NVIDIA/hyperflare-inference/blob/15547d84c9c1b04e965df2614c223a0ed7325a37/ignition/components/roce/roce_oneshot.py#L81-L101).
A typical DGPP verification row is 10 KiB. Even 26 rows fit comfortably
under their TP4 crossover for the ordinary hidden-state all-reduces.

We instrumented four ranks on a separate diagnostic build. For 39,216
successive reductions, the spread across ranks in time from previous
completion to current staging was 14.8 µs at the median and 174.0 µs at
p95. These are differences of local intervals, a proxy for producer
skew. We excluded gaps over 5 ms and never subtracted timestamps from
different hosts. The slowest rank's stage-to-completion interval was
46.5 µs at the median. A trace of one rank can charge time spent waiting
for someone else's expert kernels to the collective.

The experiment kept DGPP's one RDMA write per peer and rail. Each CUDA
block polled the generation in the last chunk of each part before reading
the part. The existing generation, index and hash checks still proved
each chunk individually. A trailer can arrive before the rest of its
data becomes visible. We checked the reduction against a CPU oracle
summing BF16 inputs in rank order in FP32 and rounding once.

The table shows µs per reduction, the median of 80 samples of the
slowest rank in each graph replay. Each replay included 20 reductions.
The delayed case rotated a 12 µs delay among ranks. Lower is faster.

| Per rank | Write | Trailer wait | Write, delayed | Trailer wait, delayed |
|---|---:|---:|---:|---:|
| 10 KiB | 13.39 | 15.26 | 26.10 | 27.13 |
| 40 KiB | 22.51 | 23.59 | 38.71 | 33.59 |
| 60 KiB | 27.04 | 26.84 | 46.15 | 37.47 |
| 130 KiB | 41.33 | 40.14 | 58.96 | 49.94 |
| 210 KiB | 53.30 | 50.13 | 65.97 | 61.20 |
| 260 KiB | 62.33 | 57.16 | 73.45 | 69.84 |
| 1,050 KiB | 182.87 | 174.12 | 192.39 | 186.67 |

### Expert reuse

The same diagnostic build counted equal-expert runs after padding
removal during short code and prose generations at one, four and six
clients. We counted each routed layer separately on rank zero. The
last column counts the pairs in each run divided by live routes.
It measures the potential reduction in weight loads issued by the
kernel. The existing expert sort already gives some L2 reuse.

| Verification rows | Layer calls | Live routes per layer | Distinct experts | Loads saved by pairs |
|---|---:|---:|---:|---:|
| 4 | 1,160 | 23.2 | 15.9 | 23.2% |
| 8 | 640 | 46.5 | 30.3 | 24.7% |
| 12 | 1,600 | 71.7 | 39.9 | 29.7% |
| 21 | 880 | 126.0 | 52.6 | 35.6% |
| 26 | 360 | 156.0 | 55.8 | 37.9% |

We compared the slot kernels on synthetic batches constructed from
these histograms. Each measurement below is the median of six groups
of 12 launches on one GB10, alternating the order. The two-row path
reads the packed weights and scales once per tile. For a 21-row
sample, the original gate/up kernel took 972 µs and the paired kernel
took 884 µs. Pairing three or four rows raised register and shared
memory requirements and slowed this projection. Issuing all five
chunks of weights per lane at once also lost to the existing 4+1 split.

A static grid for paired down projection took 588 µs against 483 µs
for the original. Keeping one tile prefetched per resident block and
compacting pairs into a work list brought this to 430 µs against
477 µs for the control in that run. This microbenchmark timed the
projections separately, excluding construction of the work list.
The serving path builds the list during the existing sort. Tests
compare the activation and output buffers bit for bit with the
original slot kernels, including padding and odd-length runs.

### Serving checks before the campaign

The following diagnostics used eight slots on four GB10s and two
repetitions of 136 tokens per request. Each cell gives median aggregate
engine decode tokens/s for **code / prose**. The transport experiments
ran in reverse order after adding the paired projections. The trailer
prototype applied to every message size in these checks.

| Projections | Receive wait | 1 client | 4 clients | 8 clients |
|---|---|---:|---:|---:|
| Original | Chunk polling | 94.5 / 55.7 | 151.4 / 123.4 | 187.1 / 156.9 |
| Original | Trailer | 96.2 / 59.0 | 152.7 / 120.3 | 186.0 / 157.7 |
| Paired | Trailer | 98.0 / 59.5 | 159.9 / 129.4 | 200.1 / 164.6 |
| Paired | Chunk polling | 95.6 / 59.1 | 158.1 / 126.6 | 197.5 / 162.3 |

The trailer advantage was small and varied across runs. With the paired
kernels it was 1.4–1.7% across the three client counts, using the
geometric mean of both classes. We kept ordinary chunk polling below
32 KiB based on the isolated reduction results. The two-rail, four-rank
V4.1 write transport uses the trailer wait from 32 KiB upward. Flag,
send, single-rail and other world sizes keep their original behavior.

The seven-draft prototype reached 86.4 / 57.9 at one client and
182.5 / 154.1 at eight with the original projections and trailer wait.
We kept five drafts. On paired projections and chunk polling, reducing
the scheduler's cost estimate from 5.2 to 3.5 ms per row raised
commits per active request in eight-client code from 2.77 to 3.02.
Mean step time rose from 97.9 to 105.8 ms and throughput changed by
less than 0.5%. Single-client coding slowed to 92.3 tokens/s. We kept
the previous cost settings. All 52 greedy replies in each of the five
comparisons matched the original eight-slot control in text, length
and finish reason.

### Final kernel profile

We repeated the December 15 Nsight Systems capture on rank zero using
`719572f06d5c` (server SHA-256 prefix `63e0786e84634b24`). We used
160-token greedy requests and the same warm-up and measurement windows.
All eight requests in common matched in prompt, reply, length and finish
reason. The profile includes target and draft projections, with the
expert sort reported separately. Times are mean milliseconds per step.

| Workload | Steps | Routed projections | Sort | All-reduces including wait | Whole step |
|---|---:|---:|---:|---:|---:|
| Prose, 1 client | 77 | 12.40 | 0.15 | 3.04 | 30.55 |
| Coding, 1 client | 38 | 17.93 | 0.16 | 3.48 | 36.93 |
| Coding, 6 clients | 40 | 67.55 | 0.19 | 10.75 | 105.16 |
| Coding, 8 clients | 40 | 74.44 | 0.22 | 15.65 | 119.87 |

At six clients the previous build spent 73.50 ms in routed projections,
0.14 ms sorting, 13.76 ms in all-reduces and 114.14 ms on the step.
The new step took 7.9% less time. Some collective wait is sensitive to
changes in the preceding expert kernels, so the trace cannot attribute
the entire 3.01 ms decrease in collective time to the transport alone.

The final receive kernel also passed the four-rank BF16 oracle with
32,760, 32,768 and 32,776 bytes per rank around the 32 KiB
threshold. Every rank checked the result for 13 sizes with and without the
rotating delay. The GPU test suite covers missing trailers, ragged
payloads and reuse of the write ring.

### Repeating the client comparison

We repeated the diagnostic with the same prompts, seeds, output budgets
and thinking setting on the eight-slot candidate `719572f06d5c`.
As before, the four ranks ran one binary, showed zero swap at both
checks and agreed on the operation stream. These are single sampled
bursts, separate from the [greedy campaign](../benchmarks.md#workload-and-timing).

| Eight clients | Initial eight-slot engine | Final engine | Initial overlap | Final overlap | [Published Hyperflare overlap](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1214-FLARE/blob/d1623077f5e4a9fc52e47e0982617545183dcca8/README.md#L166) |
|---|---:|---:|---:|---:|---:|
| Prose | 151.5 | 157.7 | 154.8 | 160.4 | 203.6 |
| Business | 166.5 | 174.9 | 170.9 | 178.7 | 245.7 |
| STEM | 174.2 | 184.7 | 179.9 | 196.7 | 288.3 |
| Coding | 177.0 | 193.0 | 178.4 | 194.5 | 286.1 |

The initial eight-slot diagnostic allowed four depth choices. The final
one allowed all six. In the steady coding window with eight active
clients, step time fell from 115.96 to 106.12 ms, with 2.58 commits
per request per step versus 2.61 previously. At the new acceptance
rate a step would need to take about 72 ms to reach 286.1 tokens/s.
At one client the coding overlap estimate was 103.8 against the
published 109.6. The deployment, sampling and client differences
described above still apply.

A separate pilot enabled draws from the draft distribution and
scheduled their verification. With the paired projection kernel and
ordinary write transport it delivered 93.6, 159.7 and 179.6 engine
coding tokens/s at one, four and eight clients. The final configuration
with argmax proposals delivered 103.8, 164.9 and 193.0. The pilot also
used a different receive wait, so these rates compare configurations
and cannot isolate the effect of sampling. We kept argmax proposals.

The remaining work with the largest potential impact is the numerical
and quality comparison of reduced-precision projections and the
measurement of how many extra drafts can be accepted per unit of
verification time. The current changes preserve the target arithmetic.
