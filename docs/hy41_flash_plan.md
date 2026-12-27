# Tencent Hy4.1-flash on GB10

Use the [model card](model_cards/Hy4.1-flash.md) to start the
four-node deployment. The notes below follow the port in chronological
order, including discarded designs. Start with the
[attention, routing, draft and transport changes](hy41_speculative.md),
[scalar verification policy](hy41_speculative.md#scalar-verification-using-the-existing-shard-winners),
[one-client output projection](hy41_speculative.md#compare-the-two-output-kernels-across-prompts),
[speculative deployment measurements](#measure-the-speculative-deployment)
and the [trace of a full speculative step](hy41_projection.md#trace-the-deployed-speculative-graph).
Earlier checks cover the [rewritten layers](#check-the-rewritten-layer-boundaries),
[verification through 32 rows](#count-all-rows-in-a-verification-pass)
and [one-client distributed dependencies](#measure-one-client-across-four-ranks).
The [width sweep](hy41_projection.md#width-sweep-on-the-release-build)
holds the prompt corpus constant from one to sixteen clients.

## 2026-12-24 · Contract and placement

The target is [tencent/Hy4.1-flash](https://huggingface.co/tencent/Hy4.1-flash/tree/0db369642c550cab91645d0c4a6bc1739da2ac0c)
at `0db369642c550cab91645d0c4a6bc1739da2ac0c`, including its tokenizer,
template, processor and generation defaults. The independent forward reference
is [Transformers PR 50903](https://github.com/huggingface/transformers/tree/aac86b4686cb8d29465a21ff9fb40c3c08b82098/src/transformers/models/hy_v4_flash)
at `aac86b4686cb8d29465a21ff9fb40c3c08b82098`. The target and the five DFly
layers live in the same index. The initial control runs the plain language model.
Test the optional components separately before enabling them.

The index and 132 headers describe 1,968 tensors and 440,533,691,524 payload
bytes. The 220,248,415,768 BF16 elements include all expert projections.
There are 8,731,725 FP32 elements (including hyper-connections, attention
sinks, compressor parameters and routing biases) and 483,272 int32 lookup
entries. No weight scales, tied head or external base model are required.
The lookup path applies the upstream per-vector E4M3 round trip after
gathering each 96-channel BF16 row, including when the legacy
`engram_fp8_embedding` field is false.

| Component | GiB on disk | Proposed placement |
|---|---:|---|
| 41 sets of 512 routed experts | 276.750 | Split each expert's intermediate dimension with matching gate, up and down slices |
| Four Engram tables | 118.018 | Split by whole heads and combine the looked-up rows |
| Other Engram weights | 0.178 | Replicate the small projection, norms and map |
| Attention including indexers | 9.303 | Split heads and output columns, replicate latent and index projections |
| Remaining MLP and router | 2.159 | Split dense intermediate channels, replicate shared expert, router and latent maps |
| Embedding and language head | 1.383 | Replicate input, split output vocabulary |
| Hyper-connections and other norms | 0.031 | Replicate |
| Vision tower and adapter | 0.869 | Replicate the vision tower and adapter |
| DFly2.1 | 1.587 | Account separately from the plain target |

The four machines expose 123.12–123.19 GiB per node with two active RoCE
ports each. The head has the least physical memory. The shared HF mount
holds the download. Stage rank images on local storage. Production at
entry is the four-rank DeepSeek-V4.1-Flash-1214 template. Retain the
original binary and restore that deployment once after isolated GPU work.

| Nodes | Plain text weights, ideal minimum per rank | Physical GiB | Decision |
|---:|---:|---:|---|
| 1 | 407.82 GiB | 123.12 | Experts alone exceed memory |
| 2 | 203.91 GiB | 123.12 | Even the experts alone require 138.38 GiB per rank |
| 4 | 101.96 GiB | 123.12 | Candidate for resident BF16, subject to replication, working memory and service reserves |

At four ranks there are 8 indexed or 16 sliding heads per rank,
384 of 1,536 intermediate elements per routed expert and 30,208 vocabulary
rows. The three-dimensional BF16 expert tensors store gate followed by up
in each expert. Check both halves and strided down columns. Account for
the uneven head vocabulary sizes in the actual memory plan. A latent
BF16 record costs 1,152 bytes per layer and token before the indexer.
Estimate load and serving peaks separately, then confirm the tightest
rank by booting and serving. The 1,048,576 positional ceiling is independent
of pool capacity.

## Implementation and experiments

Use the shared session and graph engines, page ownership, sampling and
collective machinery. Like DeepSeek V4.1 this family has n-gram embeddings
and four residual streams. Its identity hyper-connections, gated MLA,
group selection and latent experts require different arithmetic. Each of
42 layers uses its own FP32 pre/post controls and sandwich norms. Layers
0 and 1 and every fourth layer from 5 use 32 heads with a 10,000,000 RoPE
base. Select up to 511 complete groups of four plus the causal part of
the current group. The remaining layers use 64 heads, a 512-token
window and base 10,000. The first MLP is dense. Later routers choose 16
experts using biased sigmoid scores, normalize the original scores and
scale by 3.998. The shared expert sees the full 3,072 channels. Engram
layer IDs are one-based, so the four tables apply before layers 1, 11,
21 and 31. Preserve two tokens of history across every request boundary.

1. Check architecture, config, tensor shapes, precision, rank slices and
   failures offline. Compare tokenizer IDs, rendered prompts, reasoning and
   tool turns with the pinned artifacts. Exercise a small serialized
   checkpoint against a separate host forward, including the first
   differing layer. Test sparse selection, windows and per-slot history.
2. Validate GPU kernels, greedy generation, eager and graph execution,
   chunk and cache boundaries, mixed batches, cancellation and reuse.
   Compare all four operation streams and validate output independently.
3. Profile isolated release runs at one and several clients. Compare
   bandwidth and active expert bytes, grouped prefill work and padding,
   repeated cache traffic, selection and gate costs, overlap and exposed
   rank delays. With 16 of 512 experts active, a single step reads at
   least 2.162 GiB of routed weights per rank at TP4. A full pass over all
   experts costs 69.19 GiB per rank. Check small decodes separately from
   large reader spans. Measure resident image I/O separately from compute.
4. Record the prediction, control, correctness gate and rejection criterion
   for each change. Recheck per-class results, mixed-request latency,
   context and peak memory. Gate speculative proposals on exact target
   verification and rollback. Use the [campaign procedure](benchmarks.md#workload-and-timing)
   only after the optimization review and all correctness checks.

## 2026-12-24 · Placement after binding

Counting the aligned rank-local ranges including the full vision stack gives
the following worst-case weight plans in GiB. The BF12 estimate includes
row tables, allowance for escapes and outliers, and uncompressed matrices.
All three world sizes divide the stored head, intermediate and vocabulary
dimensions. Rank 3 is the largest on four nodes.

| Ranks | Native BF16 | BF12 | BF12 with DFly | Resident feasibility |
|---:|---:|---:|---:|---|
| 1 | 408.69 | 320.01 | 321.24 | Exceeds the 123.12 GiB head |
| 2 | 206.41 | 161.91 | 162.59 | Exceeds both nodes before allocating KV |
| 4 | 105.27 | 82.87 | 83.27 | 64K pool at native precision, 256K with BF12 at eight slots |

Partition checks cover the actual gathered prime ranges and strided halves.
The first 1,877 required bindings match the release tensor census. The
remaining 91 belong to DFly. Rank-local staging uses a bounded pinned
buffer and releases host encoding scratch after loading. The packed-only
loader keeps each matrix in a single resident form. See the
[native execution notes](hy41_flash_native.md).

## 2026-12-24 · DFly verification plan

Tencent's built-in assistant uses sparse target layers 25, 29, 33, 37 and
41. Reference the [vLLM DFly implementation](https://github.com/vllm-project/vllm/tree/a8a0566cc6225723bf522cc023754ee02259dda3/vllm/model_executor/models/hy_v4)
for fusion, anchor placement and sequential logit correction. Persist
the sparse group IDs and final normalized hidden vector with the paged
target cache so partial-page forks and rollback address the same prefix.
The draft computes temporary latent records. Feed only accepted rows
back into the next block. A full block uses its anchor for the first
prediction and can propose seven tokens. Size the verifier and prospective
batch for the configured depth.

The prediction is that one batched target pass with a short draft will
save more target reads than the cost of five dense decoder layers plus
the sequential corrections for a single client. Control with the plain
target on the same binary. Check the same greedy transcript after forced
rejection, prefix reuse, queued mixed lengths and generated token limits.
Use the engine's deterministic-proposal acceptance rule under sampling.
Reject a default that reduces throughput or compromises the exact target
verification contract. Test fixed depths before enabling a confidence
schedule.

## 2026-12-24 · Integrated controls

The development fixture keeps the true tokenizer, vocabulary, hidden,
attention, expert and vision dimensions. It uses three decoder layers,
shortened hash tables, two optional draft layers and synthetic weights.
Profile the optimized release graph at one and eight clients, cold
prefill to 8K and unconstrained sampling. Compare changes separately
with tracing off and the same plain or speculative setting. At eight
clients the first trace attributed 35% of rank-zero kernel time to
expert products. Test specializing the two inner dimensions of these
products at TP4. This can remove repeated row layout and tail checks
inside the MMA loop. Hold routes fixed on a real layer, check every
output bit against the existing dispatch and reject improvements
that fail to repeat above run variation. Include both sides of the
small-grid and prefill thresholds.

The real four-rank boot will test a pool of 262,144 tokens. With a
three-token draft and eight clients the largest planned allocation
is 101.30 GiB plus 1.37 GiB for driver page records. Confirm the
available headroom during loading, graph capture and long prefill
before choosing this capacity.

Specialization alone raised one-row time from 301 to 330 µs.
Three spread rows improved from 824 to 797 µs but the same test
with skewed routes was flat. At 2,048 rows both patterns were
within 1%. Discard that variant. At 2,048 rows the 64-row tile
issued 848 tiles for the skewed batch and more than 512 even for
nominally even routing. Try doubling the row capacity at the price
of reducing pipeline depth to fit in shared memory. Compare it to
the current 64-row prefill tile and a 32-row alternative for smaller
batches. Require matching output bits, including partially filled
tiles, and repeat the tests with very different route reuse.

The [larger expert tiles](hy41_flash_native.md#longer-expert-segments)
reduced kernel time for random and skewed 2,048-token batches. A
fixed, nearly even route distribution was flat. On the three-layer
development fixture, compare plain TP4 graph launches built at
`064b9fbd6543` plus local source manifests `8d8dbd0c33c6f174` and
`4bd78e710c9c65eb` (binary SHA-256 prefixes `4b50c92c8c4e2e64`
and `eafab6e29a989fdd`). Four cold probes per length gave median
engine prefill times of 0.0862 to 0.0832 s near 2K, 0.3312 to
0.3196 s near 8K, and 0.6614 to 0.6381 s near 16K. The differences
at 240, 510, 1,024 and 1,280 tokens were under a millisecond. All 36
cold prompts matched in hash and next token. Repeated and concurrent
greedy responses also matched, including two images and an image
across a prefill split. On the five-token raw prompt the expanded
NumPy forward and the service agreed on the first five IDs in order.

The same pair tested the [exact sampler](hy41_flash_text.md#host-decision-time).
Random weights yielded unusually diffuse logits. All 162 sampled
decode steps in each run needed the full vocabulary. At temperature
0.9, mean step time went from 16.1 to 7.1 ms for one client and
108.5 to 31.1 ms for eight. This isolates a worst case. Only the
trained model can establish how often such rows occur. All four
ranks used identical binaries and operation streams within each
launch and reported zero process swap. These are engineering
controls on a reduced model. No service benchmark rows are derived
from them.

Reviewing the draft schedule also exposed a request-index bug. A
fresh draft can be the only member of a batch even when it is
opening slot two or re-drafting after a sampling fallback. Publish
confidence and the host proposal mirror by physical slot. A test
reorders two requests and checks a third pending draft survives.
A threshold above one forced the verifier to check zero proposals
while the assistant still generated three. The scalar and 2, 3, 4,
6 and 8-slot graphs replayed 224 times at this depth. Greedy text
and image controls agreed with the plain server. The padding check
included early retirement. The full-depth control also exercised
cold versus cached replies for completed and interrupted histories.

## 2026-12-24 · Checkpoint controls

Use the same binary for the four-node plain and draft deployments.
Start with the shipped graph batch capacity of eight. Compare greedy
chat, code and math by decode time and tokens committed per step.
Include the default sampler separately and record actual fallbacks.
Use cold, tagged text probes for prefill. Recheck the greedy answers
across eager, plain graph and speculative verification. A longer
proposal block must amortize the extra expert reads, fully corrected
draft head and five dense draft layers. Compare fixed widths, then
choose a verification cost from observed pass times and test whether
adaptive verification helps shorter prefixes or busy clients. Keep
the plain setting if any benefit depends on sacrificing verification
correctness or does not hold for the intended concurrency.

With 128-row expert tiles, one 2,048-token chunk averages only
64 assignments per expert. Test increasing
`engine.prefill_idle_budget_tokens` for longer prompts to amortize
weight reads and reductions. Leave the scheduler free to shorten
the next chunk when a decoder is active. Compare identical uncached
prompt hashes, including short inputs, late sparse groups and one
image split. Check the actual server budget and the impact of a new
prefill on an active decoder. Reject a larger quantum that changes
answers, cannot fit on every rank or fails to improve long prompts.

## 2026-12-24 · Full checkpoint, decode limits

On rank zero the real short C1 trace puts roughly 12.4 ms per step in
the two routed products, 3.2 ms in write collectives and 1.45 ms in
the 84 single-block hyper-connection expansions. At the same prompt
length a longer, separate GPU sampling run averages about 71% active
SMs at C1, rising to 81% at C8. Active SMs can be waiting on data.
The next experiments use one plain graph and the same requests as a
control. Reject any change in greedy outputs or an improvement that
disappears in repeated unprofiled serving runs.

* Try the compact TP4 gather for independent output columns of the
  replicated shared and latent maps and the draft correction. The full
  input dot products are invariant. Saving three quarters of five
  7.08 MB matrices per MoE layer could buy 4.6 ms at 234 GB/s before
  pricing the 82 extra gathers. Check both C1 and verification widths.
* Isolate the 3,072-channel hyper-connection expansion. If its four
  streams of residual updates serialize behind aliased inputs, provide
  explicit disjoint pointers and expose the independent loads. Compare
  with splitting the short path into a normalization and a parallel
  update, keeping the reductions and order of rounding fixed. Require
  equal bits on both single- and dual-input variants and a saving of at
  least 0.4 ms over all layers, with no wider-batch regression.
* Recheck useful bytes per committed token and per pass separately,
  distinguishing the packed active weights, exceptional rows, KV data,
  payload duplication and measured device counters.

## 2026-12-24 · Interleave independent work with TP4 communication

The first graph with sharded projections records 171 collectives,
up from 89. It takes about 31.4 ms for a short single-row step and
reads about 4.79 GB of active weights. Even at 239 GB/s that leaves
11 ms for the fabric, activation traffic, selection and small kernels.
The original trace exposes about 15.7 µs of router dots and 10.1 µs of
selection per layer. Both depend on the same input as the three packed
projections. Schedule the router beside their gather. Its destinations
are disjoint and its first consumer is the routed product. The maximum
saving here is about 1 ms.

Use another stream for the first 3–4 MB of known weights at each of
three other boundaries. The attention output fold can bring in the
input projections. The routed sum can bring in both local output
slices. The output gather can bring in next-layer query weights.
At 239 GB/s their combined read time is about 1.9 ms before the
costs of L2 hits, extra launches and competition with the network.
Compare the same binary with prefetch disabled and both variants
with the serial graph. Require identical transcripts and stable gains
at one and eight slots. Check actual misses for redundant fetches.

### What the hardware read

The reference is the original TP4 graph on the pinned checkpoint.
Count one BF12 payload for every active projection and all 16 selected
experts per layer. Count one token embedding row and the 16 selected
hash rows per rank, and use native widths for the components retained
at checkpoint precision. This gives 5,896,553,316 bytes at one query.
Add 20,546,176 bytes of row indices and roughly 4.1 MB of exceptions
and raw-row deltas, estimated from the rank-zero resident image using
uniform routing for that last term. The result is 5.921 GB in decimal
units. This count is for weights. It excludes activations and KV reads.
A growing prefix adds latent pages and index keys, and a speculative
pass can visit more experts and commit multiple tokens.

Use a separate instrumented run on the head node. Sample CUPTI
`lts__t_sectors_op_read_realtime.sum`,
`lts__t_sectors_op_read_lookup_miss_realtime.sum` and
`lts__t_sectors_op_write_realtime.sum` together at 100 µs. Integrate
the 32-byte sectors from first to last streamed output update. Divide
by the engine's committed tokens and by its pass count separately.
The first token belongs to prefill. For calibration, reading a 1 GiB
buffer 192 times produced 192.002 GiB of L2 read misses at a median
239 GB/s across four runs. L2 misses are a proxy for off-chip reads.
GB20B did not expose the DRAM byte counter on this setup.

The short code probe for 79 single-token passes went from 12.57 to
5.25 GB requested from L2 per rank per pass. Read misses fell from
5.935 to 4.793 GB, consistent with sharding five replicated matrices
and skipping unnecessary short-context indexing. In an eight-request
batch over 35 passes, read misses fell from 12.65 to 11.52 GB per
pass (1.58 to 1.44 GB per token). The isolated projection and expert
changes reduced both work and bytes per step. The remaining short
pass has a roughly 20 ms weight-streaming lower bound even before
the serial dependencies between layers. Compare decode step times
without a profiler, since collecting counters slows the pass.

### Trained draft and scheduling controls

Full-width depth three on the short text control committed about
1.94 tokens per C1 chat pass and 3.10 for code and math, at about
49 ms each. Fixed depth helped all three at C1 but lost about 4%
on four-way chat. At eight requests the fixed pass averaged
92–111 ms, with strong variation in expert overlap and the number
of active requests near completion. Test both fixed depth one and
depth three against confidence scheduling. Also test a deeper C1
block with four slots. Compare against the plain target in the
same build. A 31.4 ms plain step and a roughly 3.3 ms draft price
leave about 5 ms per extra C1 verification row. Use a 26 ms
intercept and 5 ms per row as the initial curve. Recheck the price
when many requests share work.

The per-request variant can remove weak proposals for one client
while retaining strong ones for its neighbors. Each packed target
row already carries a physical request ID and position. DFly writes
its complete next proposal to that slot's persistent feed, independent
of the shorter packed verification spans. Test partial batches, early
exits, prefix rollback and rejection as well as greedy and sampled
acceptance. Reject an option that cannot recover depth or that
changes a greedy answer.

### Isolating the next release build

The next build combines communication overlap, a banded router,
vectorized K16 accumulation, a dedicated projection kernel, rolling
expert activation windows and the wider sliding-attention prefill.
On the four-rank service, 78 greedy transcripts over 18 short phases
matched the original plain control, including repeated concurrent
requests. All eight cold text probe hashes and first tokens matched
at 512, 2K, 8K and 32K with zero cached tokens. Separate 2,232- and
7,181-token cold prompts followed by 63 decode steps each exercised
the index beyond its early exit.

The optimized plain graph took 30.0–30.1 ms at one request. Turning
off weight prefetch alone raised it to 30.4–30.6 ms. All 54 greedy
answers in the reduced prefetch-off probe agreed with their matching
prompt hashes in the full control. Omitting C4 changes the prompt
offset of the C8 class in the workload generator, so the shortened
run does not isolate C8 performance. Running the hardware sampler
on all four GPUs gave 4.840–4.845 GB of read misses per plain step
on the 99-step C1 code probe and 1.499–1.502 GB per committed token
at C8. All four calibrated within 0.005 GiB of 192 GiB. Prefetch
increased misses slightly. At C1 the time saved was substantially
smaller than the sum of all the prefetched weights' stream times.

The 3,072-channel expansion result is consistent with serial loads
before the in-place updates. Adding disjoint pointers reduced an
isolated, cache-hot launch from 7.16 to 2.87 µs at one row. A separate
update launch took 2.84 µs and regressed by about 40% at 512 rows.
The one-launch variant matched both single and dual inputs through
2,048 rows and stayed within the wide-path variation.

Full per-request scheduling at depth three and eight slots initially
required 268 bus variants on a transport with 256 IDs. Run a reduced
three-option control. Since each replay waits for DFly confidence
before choosing the next batch layout, test one executable per shape
while keeping both verdict events. This halves the four-option
requirement to 134 IDs. Check the boot count, slot reuse, changing
depths and repeat the fixed-control comparison before choosing a
template.

## 2026-12-24 · Fuse the hyper-connection update with its next projection

The post-sharding C1 trace shows 1.75 ms in hyper-connections per
step, with the expansion, dot products and collapse all serialized.
Test feeding each of the eight mixer projections directly from the
preceding residual update. Redundant per-block normalization buys
eight times the parallelism over the one-block residual update and
eliminates a global handoff. Keep old and new residuals disjoint
until all projections complete. Keep each lane's FMA order, BF16
rounding and final reduction tree exactly as in the old kernels.
Compare a single layer at 1–32 rows with hot and cold weights and
require matching residual bits, mixer coefficients and next state.
Reject the fusion if redundant reads or the extra storage outweigh
the eliminated launch and round trip.

On GB10 the scratch kernel matched all updated residuals and FP32
mixer coefficients at 1, 2, 4, 8, 16 and 32 rows. At one row with
hot weights it reduced 9.0 µs to 7.95 µs. Cycling nine weight sets
gave 11.1 µs for the original and 11.5 µs for the fusion. Keep the
separate kernels. Real decode streams the experts between uses.

## 2026-12-24 · Attention sharding and the verification batch

On the previous build, fixed depth one gave 1.63–1.82 committed tokens
per single-client pass at about 37.5 ms. Depth seven took 59–63 ms
and returned 1.94 tokens on chat, 3.44 on code and 4.43 on math.
The last two draft positions never landed on the tested chat or math
requests at either concurrency. This recovery is too small to justify
cutting capacity to four clients. The three-option per-request control
with up to three proposals gave 3.10 tokens per code or math pass in
45–47 ms. Use the four-option control to check whether verifying just
one position when other positions have low confidence recovers the
chat benefit of fixed depth one. Also check adaptive scheduling with
a shared batch depth. The latter requires fewer shapes, but one weak
request can limit other clients.

Measure the combined cost of the new quarter-width attention projections,
concurrent gate, value expansion and output prefetch. Check the graph
operation count and full cold prompts at the 8,192-token idle budget.
Compare to the previous 30 ms single-stream graph. A 1 ms gain here
needs about 24 µs per layer. Check headroom with counters on all GPUs,
especially whether the prefetch traffic also increases the bytes read.
At 9–32 verification rows the initial attention projections are still
replicated. Check whether extending this split past eight rows can
recover a material part of the busy pass and preserve layer results.

The integrated attention build at source checksum
`9ac9a5a6b230b924` gave 213 collective nodes per target graph. All
78 short greedy responses matched, as did eight cold next tokens and
both longer continuations. With the schedule enabled the boot log
reported four choices and 134 bus IDs budgeted. An unconstrained
code probe, 99 tokens at one client and 376 at eight, averaged 4.60
and 1.47 GB of L2 read misses per committed plain token. The four
GPUs agreed within 0.2%. Adaptive verification used 7.70 GB for a
pass committing 2.475 tokens at C1, or 3.11 GB each. At C8 the
corresponding figures were 18.6 GB, 15.04 tokens and 1.24 GB each.
This was a different, longer sequence than the 32-token controls.

The single-client plain step fell from 30.0 to 28.5 ms. The
100 µs sampling run still gives only 148 GB/s at one client.
Test with a 1 ms counter interval and a separate uninstrumented
run on identical prompts. Check whether sixteen busy clients
increase throughput despite more distinct routes. For the
single-client gaps try using the previous layer's output gather
to bring in both owner slices of the low-rank projections,
followed by the gate. Compare it with gate alone and with only
the slices. Simulate the previous gather plus mixer and the
following gather with their observed delays. Include the cost of
the prefetch. An isolated 10 µs improvement per layer could save
0.42 ms per serving step. Require exact messages, cache and selected
groups. Reject savings that vanish on the real network.

### Wider attention groups and lookahead

Test complete layers with the trained packed weights on a peer.
Supply remote projection slices from independently computed full
matrix products and delay the gather by 32 or 48 µs on the main
stream. Keep both rail payloads and all four owners' message layouts
in the checks. Charge 42 µs in both controls for the preceding
gather and residual operations. Use the same input positions at
124 and 8,192 cached tokens. Alternate controls over seven groups
of 24 replays after four warmups each.

At four rows and 124 past tokens the sliding layer took 292 µs
when reading 4 MiB of gate weights ahead. Starting with the two
low-rank input slices, then the gate, took 279, 266, 265 and 265 µs
with 8, 12, 16 and 20 MiB budgets. At eight rows these times were
300, 288, 297 and 298 µs. The indexed layer was close to flat.
Use 12 MiB, bounded by the configured window. Skip this prefetch
before Engram since its own reads would evict the data.

At 32 rows the indexed layer at 124 past tokens took 342 µs
without the split and 294 µs with a 32 µs gather. Even with 48 µs
it took only 311 µs. Sliding took 404, 387 and 404 µs, respectively.
The same comparisons with 8K past tokens were 720, 677 and 693 µs
indexed and 447, 430 and 446 µs sliding. Dispatch to the regular
multi-product GEMV at 9–32 rows, keeping the gate on the side stream
and skipping the serial copy of that product on indexed layers.
The 1, 4, 8, 9, 16, 17, 24 and 32 row owner checks compare each
received channel to the original BF16 products. Local measurements
include gathering the simulated peer slices. They cannot establish
how the handshakes respond to competing traffic on real GPUs.

### Prefill and verification follow-up

Of 12.6 seconds in a separate series of profiled prefill launches,
the hyper-connection operations occupied 1.25 seconds. Each wide
update wrote four streams to memory for the dot and then reread
them for the collapse. Test doing the three operations in one
block per token with the trained hidden width, preserving each
per-thread FMA chain and both BF16 round trips. Skip the fusion
before an Engram update or the last readout. At 8,192 tokens it
reduced isolated attention update cost from 4.44 to 2.71 ms and
the feed-forward update from 4.80 to 2.99 ms. Compare cold probes
at 512, 2K, 8K and 32K on otherwise identical deployments. Require
every first token and every continuation to survive the change.
The [native implementation notes](hy41_flash_native.md) also
cover the real-route padding distribution, grouped prefill and
the narrow down projection's register exchange.

The same build uses the owner gather for the Engram keys and
value and lets the five DFly layers share the target's events.
The merged four-rank graph should have 217 collective nodes for
a plain token and at most 239 for depth three. Check every rank's
operation stream and actual graph count. Verify the new paths
under padding and reduced-depth recovery, including a zero-depth
tail and corrected sampled decisions.

### Prefetch rates

With the 12 MiB budget the plain graph spends 10.0 ms per
single-client step in prefetch kernels, of which just 0.24 ms
runs alone. An earlier finish could still reduce competition
with the gate. Test the full and medium rates against light at
the input and output projections separately. On the boundary
also try halving the light grid to check whether contention
lengthens the gather. Reject gains smaller than the repeat
spread and inspect narrow and wider verification steps.

A plain eight-row trace still exposes 2.04 ms of attention on its
own. The output prefetch currently stops at four rows. Recheck
whether it pays at 8, 16 and 32 now that input projections are split
throughout. A longer runway in the wide attention kernels may hide
more reads. Holding 124 and 8,192 cached tokens per request separates
these savings from interference with latent reads. Compare 0, 4, 8,
12, 16 and 20 MiB under the same input prefetch, with an eight-block
alternative at 8 MiB. Only promote repeatable wins without a context
regression.

Full boundary speed raised the sliding-layer median from 279 to
284 µs at four rows and from 395 to 404 µs at 32. The eight-block
grid in turn cost 293 µs at four rows. Neither medium nor full
output prefetch improved both types of layer by more than the
repeat variation. Keep the light rates.

Replaying the complete graph of one layer with a 23 µs simulated
gather and 22 iterations per arm in six rounds, the 8 MiB window
reduced the eight-row sliding case from 295 to 285 µs at 124 past
tokens and 330 to 319 µs at 8,192. The indexed case improved from
200 to 190 and 303 to 297 µs. All 5–8 row points benefited. At
9–16 the sliding layer no longer improved consistently. The switch
to tiled probability-value products at 17 reopened a 5–12 µs
opportunity at 17–32 rows. Wide indexed layers improved at short
contexts but lost 10–30 µs at 8K past tokens. Limit output prefetch
to 1–8 rows and the tiled sliding path. Leave the draft cutoff at
four. Test these settings on real layers alongside the next expert
load change.

### Scheduling against the revised pass cost

The full four-option schedule and fixed depth three still check
all three chat positions on many requests that reject in the first
position. At four clients, fixed depth three on the previous build
recovered about 1.91 tokens per active slot and cost 80.9 ms per
pass. Plain took 45.9 ms but had one more advantage, no partially
filled tail of a verification batch. The fixed control lost about
7% on this case. The math class recovered 3.35 tokens per slot.
Use the same 26 ms intercept and compare the measured 5 ms row
price with an 8 ms penalty to account for overestimated confidence
and the cost of fragmented batches. Check whether this helps chat
without removing the end of profitable math and code blocks.
Compare with fixed depth on the same binary and preserve the
accepted transcript. Separately test the throughput limit of
sixteen plain slots using the same 262,144-token pool.

## 2026-12-24 · Review of the full checkpoint

The original four-rank run used the pinned snapshot above. The
download verifier checked revision, metadata and shard lengths
on all nodes. The loader also checked the model bindings. The
original graph restored 3,778 of 3,778 target chunks. The draft
uses 49 additional chunks. The packed resident totals were
87,114,805,504 bytes (560 matrices) and 87,531,998,976 bytes
(605 matrices), before context and scratch. Staging locally
avoids repeated large strided reads from the shared mount. The
driver, graph and context costs remain significant with the
packed weights even after removing redundant decode reads.
The resident images intentionally retain full copies of small
replicated weights so that wide prefill and eager execution can
use the same loader and message format.

### Correctness controls

For the raw prompt `The capital of France is`, the five input
IDs were 802, 8778, 299, 12749 and 341. The independent NumPy
forward and the original four-rank service returned token 5586
(space and two underscores). Both put IDs 15641, 30558 and 220
next in order. The gap to second was 0.7102 in the reference
and 0.7692 on the server. The fifth candidate differed. NumPy
placed a space with five underscores 4.013 below the winner.
The server placed a space with four underscores 3.971 below it.
The CPU reference uses expanded KV and BF16 rounding of individual
expert outputs. The device uses absorbed attention and an ordered
FP32 expert sum before the TP fold. This comparison supports the
top prediction only. It does not establish exact real-model logits
or isolate the cause of the fifth-place difference. The chat
template produced the direct answer Paris.

The trained greedy controls compare generated text to the original
server, using identical prompt hashes, both repeated and batched
requests and unchanged end conditions. Short probes cover chat,
code and math. Cold text probes use disjoint tags, verify zero
prefix attachment and compare the first token. Longer code
continuations exercise the sparse selection boundary and later
pages. A separate 23,645-token prompt and eight simultaneous
2,383-token requests exercise both long and mixed prefill.
Temperature-controlled draws check the sampler and its fallback
behavior separately. Sampled rates are sensitive to actual replies.

Sixteen plain requests increased aggregate decode throughput but
reduced per-client rates. With only two rows per slot available,
test one fixed proposal per request on the same prompt stream.
Check whether greater reuse of expert weights compensates for
running the assistant, and record throughput at 1, 4, 8 and 16
requests. Compare cold memory headroom with the candidate template.

### Release diagnostics and limits

These are engineering controls for the four-node implementation. They
do not constitute a published service campaign. The base revision was
`064b9fbd654367323e9406bfa30805c26a2b2ba5` with local changes. We
captured the source manifest and release executable separately. The
penultimate target and fixed-depth control used binary SHA-256
`e51d4dba0f1dbf277b24cbe5f55aeb16029bb01a2b215ee98bb0b592c468c047`.
A regression case for the minimum four-token index budget exposed a
zero-byte allocation. At that size the current group is implicit and
no previous group is necessary. Skip the empty plane and permit a null
group pointer for this case. Both the normal and current-group-only
synthetic graphs matched their ordinary forwards across prefix cuts.
This change does not affect the shipped checkpoint's 2,048-token budget.

The final executable SHA-256 is
`e38b55673bd654ccc2fd4bf5595409b3f26b814da961035a4ee8761083da0570`.
The source manifest including the selected deployment configuration
has SHA-256 `7de987c120dd5fd51564b2e9caebd95718fc39dea6074ca2feb487d06c42b218`.
Source manifests count the sorted repository-relative file names and
SHA-256 sums under `src`, `apps`, `cmake`, `deploy`, `tests` and the
root `CMakeLists.txt`. They include new files. The executable was
identical before and after the template price selection.

* **Storage and placement.** At a short plain step, sum all 16 expert
  slices per layer, the five sharded MLP projections, owner slices of
  the attention and Engram projections and the other active weights.
  Skip index query rows while the prefix fits. This gives 4.427 GB of
  payload and 16.9 MB of row indices per rank before exceptions.
  The 99-token probe measured 4.481 GB of L2 read misses per token.
  The 38 MB difference includes incidental reads and cache effects.
  Replicated full matrices remain available for eager execution and
  wide prefill. Neither smaller world fits, even without a draft.
* **Compute, layout and fusion.** Short expert bandwidth depends on
  route overlap. In the local one-row control, packing adjacent loads
  reduced the cost of a complete routed layer from about 222 to 210 µs.
  A 42.8 MB payload at 237 GB/s requires 181 µs. Even eliminating every
  excess cycle in these layers would save only about 1.2 ms at C1.
  At the other end of the range, separate short and wide grids cut the
  trained 8K prefill expert cost by 3.3–5.7%. Fusing wide residual
  updates also paid off. The single-row fusion did not.
* **Attention and state.** The longer probes cross group selection
  and tile boundaries. Plain decoding took 26.8 ms at C1 and 28.1 ms
  after 23,645 prompt tokens. Index selection and paged cache access
  matter more for long, unrelated contexts. The extra work at this
  length costs about 1.3 ms in total. Short contexts cannot recover
  this time. The [attention controls](hy41_attention.md) compare
  output, index groups and cache data.
* **Transport and overlap.** A 25-step node trace before the last
  two local kernel changes measured 28.01 ms C1 and 58.71 ms C8.
  Of 4.58 and 5.30 ms in collective kernels, just 0.39 and 0.56 ms
  ran alone. Only 0.24 and 0.16 ms of prefetch ran alone. The gap
  between graph executions accounted for 0.98 and 0.89 ms under
  tracing. These figures describe gaps. They exclude the indirect cost of
  contention. Overlapping kernels and memory traffic cannot be
  added as independent savings.
* **Drafting.** Compare the [complete corrected head](hy41_flash_text.md#dfly-selection-and-cost)
  with screening. A score below the cutoff can become the winner
  after correction. Exact rescoring of the shortlist cannot remedy
  that case. At 24 rows the experimental screen was also more
  expensive. Keep all candidates. Price proposals separately from
  the rows verified. Against a single depth for the whole batch,
  choosing depth per request reduced the four-client chat penalty
  and helped eight-client code. A shared depth still won slightly
  on eight-client math. The 8 ms setting is a scheduling penalty.
  It does not claim a constant marginal time for each added row.
* **Concurrency.** With the same KV pool, 16 slots and one draft
  fit the 32-row maximum. They gave higher aggregate throughput,
  particularly on code and math, with less reuse of the assistant
  for a lone code request. All 174 responses matched the 16-slot
  plain graph. The 752-token hardware probe averaged 0.762 GB of
  misses per committed token over 28 passes. The uninstrumented
  run needed 29 passes, so we do not combine its timing with this
  counter result. Two repetitions ranged from 216 to 258 tokens/s
  on the short sixteen-way code case. Admission order, unfinished
  tails and expert reuse contribute to variation. The 16-slot
  option is documented separately on the model card.

### Counter cross-check and remaining headroom

A separate 1 ms CUPTI run on all four ranks recorded between
192.128 and 192.132 GiB of L2 misses for the 192 GiB calibration.
This is within 0.07%. The four GPU read rates were 235–238 GB/s.
Count L2 sectors from first to last streamed token. The counter
can include other device clients and cache effects. Treat it as
a proxy. Neither total L2 requests nor read misses plus all L2
writes directly measure DRAM traffic.

On the optimized plain code probe at one request most of the
7.21 GB requested from L2 consists of compulsory reads plus
later local hits on prefetched weights. Misses accounted for
4.481 GB per committed token. At eight requests the corresponding
figures are 2.224 and 1.461 GB per committed token. The 1 ms sampler
still raised plain step times by 9.2% and 7.9%. Dividing the
measured misses by the matching unprofiled 26.84 and 60.80 ms
steps gives estimated read rates of 167 and 192 GB/s. This is
70% and 81% of the calibration. In the unrealistic limit where
all other costs vanish, the same misses would require 18.9 and
49.3 ms. The difference includes selection, integer decoding,
synchronization, writes, partial active batches and dependencies
between products. It cannot all be regained by a faster collective
or expert projection.

In the shipped template the 99 committed tokens took 40 profiled
passes and 41 unprofiled ones. Read misses averaged 7.43 GB per
pass, 3.00 GB per token and about 166 GB/s under the profiler.
Use separate results for the two runs. The 376-token batch took
25 passes with 161 active request rows in both, with identical
acceptance counts by draft position. Its 17.98 GB per pass is
1.195 GB per token or about 188 GB/s against the unprofiled
95.48 ms per step. This estimate is specific to the prompts,
acceptance and concurrency. Full-step bandwidth is still below
the isolated streaming ceiling even where expert products approach
it. The goal remains more correct tokens per second. Prefetching
more data after it ceases to save time raises traffic at a cost.

### Deployment validation

The four-node template loaded all 605 packed matrices, restored all
target and draft chunks, used the 8 ms row price and recorded 239
collective nodes in its first variant. The largest relevant estimate
on the head was 102.42 GiB plus 1.38 GiB for page records. Node memory
available at listening was 12.09 GiB on the head. The lowest snapshot
during the checks was 10.91 GiB. Process swap remained zero on each
rank. Each rank ran the recorded binary and the operation streams
agreed at shutdown. Independently, the plain eager run matched the
graph on repeated, concurrent and image requests.

The final 78 greedy replies and the eight cold probes matched the
original graph. Median cold times fell from 5.29 to 3.48 seconds
near 8K and from 20.78 to 13.19 seconds near 32K. The idle budget
and its floor are both 8,192. Under load, a 2,601-token admission
advanced at 1,024 tokens per tick. The simultaneous response had
25 ms median and 584 ms p99 between client-visible updates, down
from 50 and 705 ms in the original check. These are service gaps,
not decode-step times. An interactive deployment should consider
that tail latency when choosing a prefill budget.

The service checks covered reasoning, structured JSON, required
tool calls, sampled text, logit bias, streaming, padding to wider
graphs, early exits and eight interrupted or completed cache cases.
Fifteen of 322 sampled decode steps used the exact gather fallback.
Images passed color, streaming, multi-image, concurrent and prefix
tests. Repeating an image that crossed the idle boundary reused
8,603 of 8,604 positions. A twelve-image history reused 12,925 of
12,926. That run predates [native video support](hy41_flash_text.md#native-video).
Deferred tool search remains unsupported. The 262,144-token shared pool was allocated.
No claim is made about fully populating it or running at the
checkpoint's million-token position limit.

The original four-rank DeepSeek deployment was restored once after
testing. The resolved configuration matched byte for byte and the
original executable hash matched on all four nodes. The health
endpoint returned success, the model metadata changed only in its
creation timestamp and the four processes reported zero swap.

## Four-rank decode and serving checks after the scheduling changes

These are development diagnostics on base
`064b9fbd654367323e9406bfa30805c26a2b2ba5`, source manifest SHA-256
`8b9b261f7dbe634f854ca21e4dee3a36666e56665a44a34f3af9501808b92b98`
and release binary SHA-256
`e2a61cd7f4263f51ce468e0419242bd1c1139e1865828e4770c2d985c0eb880e`.
The earlier production restoration applies to the preceding campaign.
These checks used a dedicated fabric and ended with the test servers
down. Use the [campaign procedure](benchmarks.md) for publication.

The [router schedule](hy41_projection.md#scheduling-the-router-against-the-input-projections)
now gives the GPU two independent branches at narrow widths. A
captured test checks that the expert input and route-table branches
join before the first product. The
[expert kernel](hy41_projection.md#reusing-the-first-bf12-sign-plane)
overlaps the final gate and up weight reads with work on the middle
columns. Workers that still have open requests after a scheduler tick
use a bounded on-core wait for the next journal record on WFET hosts.
The wait lasts up to 500 µs with parks of up to 10 µs. It applies
to all models using that journal. Idle workers still block.

Run the [example](../deploy/cluster_hy4.1-flash_bf16_w4.example.json)
and a separate copy with drafting disabled. Each boot checked rank
hashes, zero process swap and identical operation streams. All 78
greedy short replies per boot matched the original control. The
example passed the service API, logit bias, grammar, padding, early
retirement, cancellation, image and image-prefix checks. The longer
continuations matched at 23,645 prompt tokens for one request and
19,064 total prompt tokens across eight requests. Cold prefill took
0.430, 1.055, 3.579 and 13.673 seconds at the nominal 512, 2,048,
8,192 and 32,768 lengths, medians of two probes with zero cached
tokens each.

On the longer plain code control the 99 single-client decode steps
took 2.630 seconds. The 47 eight-client steps took 2.826 seconds for
376 committed tokens. The same boots with 1 ms counter collection on
all ranks took 2.858 and 3.042 seconds. The read-miss proxy averaged
155.1 and 179.8 GB/s per GPU. Using the matched unprofiled times
gives estimates of 168.5 and 194.6 GB/s. At the larger width that
means 11.70 GB per step. A sustained read of that size at 234 GB/s
takes 50.0 ms, leaving about 10.1 ms of the observed 60.1 ms to
explain. It would be incorrect to count that entire difference as
removable idle time.

The example's longer eight-client case took 25 passes, 161 active
request rows and 376 committed tokens in both runs. Acceptance counts
were 117/159, 64/136 and 41/107 by proposal position. The profiled
read-miss rate was 177.1 GB/s. The estimate using 17.99 GB per pass
against 2.346 unprofiled seconds was 191.7 GB/s. The example moved
1.196 GB per committed token compared with 1.463 GB for plain decode.
At one client, collecting counters changed the pass count from 41
to 40. Report the measured 169.9 GB/s on that run separately.

## Release checks with batch verification

Development checks used base commit
`064b9fbd654367323e9406bfa30805c26a2b2ba5`, source manifest SHA-256
`819bc0d1a6913c48cb91ff998a39efe459d70471bd6ba0a7100ae311d396b7d9`
and release executable SHA-256
`f193ac902fc7b7f68049ba491d9c0f1399ff64fdf1572f762907dbd14201308a`.
The [verification change](hy41_projection.md#scheduling-dfly-across-a-batch)
selects a captured graph using measured pass cost, prefix survival
and the remaining output budget. These probes ran one world at a
time on a dedicated four-node fabric. They ended with the diagnostic
servers down. They are separate from the publication campaign.

Run the [template](../deploy/cluster_hy4.1-flash_bf16_w4.example.json)
and a control with drafting off, the same 262,144-token pool and
eight configured slots. Check process swap and binary hashes before
and after each run and compare all four operation streams. Both
boots passed those checks. Both matched all 78 short greedy replies
from the original server and the text and image controls. The template
also passed long continuations, streaming, API, early retirement,
padded batches, cancellation and image-prefix reuse checks. All
eight cold prefill probes matched with zero cache hits. Median
prefill took 0.423, 1.036, 3.477 and 13.223 seconds at the nominal
512, 2,048, 8,192 and 32,768 token lengths.

For the longer code control use one cold repetition of 100 tokens
at one client and 48 per request at eight. Count only tokens from
decode steps and divide by total engine decode time. Profile
separately with 1 ms CUPTI sampling on all four ranks.

| Clients | Draft | Decode tokens | Steps | Engine ms | Decode tok/s | Profiled L2 read misses, GB/s per GPU |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Off | 99 | 99 | 2,611.0 | 37.92 | 155.7 |
| 1 | DFly | 99 | 41 | 1,673.0 | 59.18 | 169.9 |
| 8 | Off | 376 | 47 | 2,820.8 | 133.30 | 181.0 |
| 8 | DFly | 376 | 25 | 2,334.9 | 161.03 | 177.1 |

L2 read misses approximate external reads. Counter collection
increased plain engine times by 9.0% and 7.3%. With identical
prompts, outputs, rows and steps the plain 4.485 and 11.700 GB
per step imply **estimated** rates of 170.1 and 194.9 GB/s using
the unprofiled times. Compared with a 234 GB/s read stream, the
26.37 and 60.02 ms steps exceed the corresponding read times by
7.21 and 10.02 ms. See the [fixed payload controls](hy41_projection.md#fixed-weights-and-dependency-costs)
for an experiment on those same routes. The
[whole-step trace](hy41_projection.md#trace-a-complete-decode-step)
partitions the remaining difference using GPU timestamps and
separate 10 and 20 µs counter captures on all four ranks.

At one client the profiled draft took one extra third-position
attempt, 26 instead of 25. At eight it took 161 active request rows
instead of 163. Neither supports a paired unprofiled bandwidth
estimate. The eight-client counter runs give 1.183 GB per committed
token with DFly and 1.462 GB without. Fewer bytes per answer can
make a faster server report lower bandwidth.

For a separate comparison use the same 48-token, five-class input
sequence as the policy experiment. All 120 replies matched the
original arm. The combined policy gave 126.03 decode tokens/s at
four clients and 168.81 at eight, up from 121.42 and 166.93 on
the earlier diagnostic binary. At eight clients prose fell from
145.05 to 141.81 tokens/s. At four clients JSON was essentially
flat at 160.88 versus 161.16. The comparison uses different boots
and different preceding workloads. The paired policy arms in one
process give a tighter control on the individual changes.

## Check the rewritten layer boundaries

The first [layer changes](hy41_projection.md#replace-the-layer-boundaries)
applied to one through eight decode rows. They include projection
epilogues, a fused residual update, direct consumption of gathered
outputs and overlap of weight fetches with normalization. Use base
`a629f38ec83f09f49ba81f27b8e03bfd8fb46b9e`, source manifest SHA-256
`ae13991c8262587dc246cb3b6136343287e80974343e6a8a3b4664fb780b4704`
and release executable SHA-256
`0c6ab8ff460a12722c82762a114c2b45a010a632b76d17ece0010db9c287a450`.
The earlier build is the [batch verification control](#release-checks-with-batch-verification).
These are developer checks on a dedicated four-node fabric. Run
each world alone. Confirm the executable and zero process swap on
each rank and compare operation streams at shutdown. These checks
ended with the test worlds down, outside a publication campaign.

Use the code prompts from `scripts/timed_load.py` with no warmup
and greedy sampling. Issue 100 tokens at one client, then 48 each
at eight. These are 62 and 426 total prompt tokens. Repeat the
pair under 1 ms PM sampling on all four ranks. Stop sampling and
repeat the original pair three more times. Require identical
prompts, responses and zero cached tokens throughout. Divide
committed decode tokens by total engine decode seconds across the
four unprofiled bursts at each width. Exclude the first token
per request. Report prefill separately.

For the plain control turn off drafting in a copy of the four-rank
template and remove the other `mtp_*` keys. The two binaries
executed 99 and 47 steps per burst with 99 and 376 decode tokens.
Before → after, plain decode rose from 37.82 to 38.81 tokens/s
at one client and from 132.94 to 135.25 tokens/s at eight. The
slowest new burst beat the fastest old burst at both widths.
Cold prefill medians were 0.200 → 0.201 seconds and
0.351 → 0.351 seconds on these short inputs.

All values below are per GPU. The counter measures L2 read misses.
The paired estimate uses the miss volume of the sampled run and
the engine decode time of the immediately preceding unprofiled
run. The counter added 8.8% and 8.0% to the new decode times.
Read volume changed by less than 0.5% at both widths.

| Plain code | Miss GB per step | Profiled GB/s | Paired estimate GB/s | Fraction of 234 GB/s by estimate |
|---|---:|---:|---:|---:|
| Earlier, 1 client | 4.487 | 155.86 | 170.21 | 72.7% |
| Rewritten, 1 client | 4.484 | 159.95 | 174.02 | 74.4% |
| Earlier, 8 clients | 11.649 | 180.25 | 193.80 | 82.8% |
| Rewritten, 8 clients | 11.701 | 182.17 | 198.08 | 84.6% |

The [deployment template](../deploy/cluster_hy4.1-flash_bf16_w4.example.json)
enables adaptive DFly. The number of rows in a verification pass
can exceed eight, where these changes do not apply. During counter
collection, the single-client run attempted 26 third proposals,
compared with 25 immediately before profiling. At eight clients
the two runs used 161 and 163 active rows. Report only the directly
sampled 174.19 and 178.21 GB/s, or 3.077 and 1.180 GB per committed
token. These differ from the paired plain estimates above in both
work and timing method.

In the adaptive comparison the earlier and rewritten binaries
delivered 59.98 and 61.74 decode tokens/s at one client. The older
build took 40, 40, 41 and 41 passes across the four bursts, the
rewritten build took 40, 40, 40 and 41. At eight, both ran 25 passes
each time. They delivered 161.94 and 161.97 tokens/s. Treat that as
flat. Both code controls, the short chat, math and code set and the
longer contexts matched the reference. The temperature 0.9 probe
ran separately and is excluded from deterministic comparisons.

### Start the next kernel during 120 transfers

The [live overlap experiment](hy41_projection.md#start-live-consumers-during-a-transfer)
identified two places where a consumer has work ready before the
collective finishes. The four-rank capture now requests programmatic
release at 79 transfers before the residual update and 41 reductions
before the paired output projections. The former can issue coefficient
prefetches across the batch. The latter can load the first packed
weight block. The other exchanges keep their existing ordering.
The default reducer methods fall back to ordinary reduction and
gather, and the bus keeps its protection for processes with more
than one live bus.

Use the same base revision with source manifest SHA-256
`2015e3c94c736f1801bc466227422a380f31fc7b8484cd1a849e99ea04dcacf2`
and release executable SHA-256
`c91f725a497e732d2dfc1921d0cc7146f1a75696b57b4bce83720b6eeec1eadd`.
The GPU regression test releases a consumer with the activation
buffer still filled with invalid data and waits before copying
the real input. It checks the programmatic edge and compares every
output bit for both projection groups and the two residual layouts
at one and eight rows. Run the 15 Hy4.1 CTests, the PDL audit, the
flag protocol and bus tests and Compute Sanitizer memcheck on the
projection and kernel tests. For the bus graph, row and stream test
use `DGPP_TEST_FILTER=flag`.

Across the four plain code bursts described above, the new schedule
took 25.46 and 58.87 ms per step. That gave 39.28 and 135.89 decode
tokens/s at one and eight clients, up 3.9% and 2.2% over the earlier
batch verification control. Cold prefill medians were 0.201 and
0.353 seconds. The separate short greedy chat, code and math probes
at one, four and eight clients gave 39.14, 97.05 and 139.90 decode
tokens/s, versus 37.65, 94.54 and 136.91 on the earlier binary.
Across the whole plain boot all 124 token ID sequences matched
the earlier boot, allowing for request order.

With 1 ms counters the four GPUs averaged 161.14 and 182.69 GB/s
of L2 read misses. Profiling added 8.6% and 7.8% to decode time.
Applying the measured 4.449 and 11.656 GB per step to the matching
unprofiled runs gives 174.76 and 198.09 GB/s per GPU. Those estimates
are 74.7% and 84.7% of the measured read stream. At eight clients
the overlap change increased tokens/s with almost unchanged estimated
bandwidth because the measured miss volume also decreased slightly.
The comparison to reading the same number of bytes at 234 GB/s
leaves 6.45 and 9.06 ms per step, including computation and
dependencies. It does not establish that all this time is removable.

With adaptive drafting this build delivered 62.05 and 162.37
decode tokens/s at one and eight clients over four code bursts.
The single-client rate increased from the original 59.98. At eight
clients the original delivered 161.94. The eight-client result led
to a check of the actual sizes of the verification passes.

### Count all rows in a verification pass

For each replay the target runs one base row per graph slot and
the additional verification rows shared by that batch. The scheduler
reports the latter in its per-request verify depth summary at shutdown.
In the first rewrite's deployment check all 215 eight-slot batched
replays used more than eight rows. The original fusion limit missed
every one of these replays. This count covers the entire boot, which
includes multiple workloads.

Use `python3 tools/hy41/verify_shapes.py "$before" "$after"` with two
completed TP4 log directories. The [report](../tools/hy41/verify_shapes.py)
matches captured kernel counts to the scheduler's replay histogram
by slots and extra rows. It checks matching operation streams across
ranks in each boot, graph copies, the shape inventory and agreement
of all four ranks. The weighted count uses the second boot's mix
on both sets of graphs. It counts kernel launches within the
per-request batched path. It excludes scalar replays, fixed-depth
passes and prefill. A count difference alone does not measure time.

The residual kernel assigns one block per row. It can read the
gathered output in rank order through the largest 32-row batch
without adding any cross-row reduction. The paired projection
kernel and the early launch before it still require at most eight
rows. The wider batches keep their existing projection kernels.
Check each of the 32 widths against the standalone BF16 and FP32
results, the fallback at 33 and delivery after early release at 32.
With 36 MiB of rotating coefficients the isolated update using a
direct gather took 10.52 µs at 24 rows and 13.62 µs at 32, against
14.15 and 15.78 µs for the separate passes.

The new serving binary used the same base revision, source manifest
SHA-256 `df46bca1f5cc50cd8df3301a1ee39f8a46c34d20335c7ee39ae9c424beade9c0`
and executable SHA-256
`d00d930517767630dedf4a6b4a37b966d5d50abda0219c37c12953e979f66955`.

On every rank 44 captured graphs lost 195 kernels each. For eight
slots and 24 extra rows the graph went from 2,116 to 1,921 kernels.
Of the 218 eight-slot replays in the per-request histogram, 217 used
the wider path. Across all slot counts the same mix of replays would
have launched 57,330 more kernels per GPU on the previous build.

With adaptive drafting, the four code bursts averaged 61.95 and
163.08 decode tokens/s at one and eight clients. Cold prefill medians
were 0.202 and 0.386 seconds. Compared with 62.05 and 162.37 before
widening, the change at either width was under 0.5%. The sampled
runs averaged 174.27 and 179.27 GB/s of L2 read misses per GPU,
or 3.065 and 1.181 GB per committed token. The third proposal count
at one client and the active row count at eight differed between
the sampled runs and their controls. Keep these measurements separate
from the paired estimates for plain decode.

The short mixed workload delivered 62.69, 120.97 and 179.59 decode
tokens/s at one, four and eight clients. The previous build delivered
62.71, 119.84 and 178.08. With 23,645 prompt tokens for one request
and 19,064 across eight, single long code bursts delivered 63.87 and
237.00 decode tokens/s after 9.474 and 7.126 seconds of prefill.
The separate cold probes at nominal lengths 512, 2,048, 8,192 and
32,768 took median prefill times of 0.424, 1.036, 3.483 and 13.216
seconds, with zero cached tokens in both trials at each length.

The same executable with drafting disabled delivered 39.18 and
135.58 decode tokens/s over four code bursts, up 3.6% and 2.0%
from the [batch verification control](#release-checks-with-batch-verification).
Cold prefill medians were 0.201 and 0.353 seconds. All four bursts
at both widths beat the fastest corresponding control. Profiling
added 7.7% and 8.3% to the paired decode times. As before, estimate
the unprofiled rate from sampled miss volume and the immediately
preceding matching burst. L2 misses are a proxy for memory reads.

| Plain code | Miss GB per step per GPU | Profiled GB/s per GPU | Paired estimate GB/s per GPU | Fraction of 234 GB/s by estimate |
|---|---:|---:|---:|---:|
| 1 client | 4.454 | 161.06 | 174.18 | 74.4% |
| 8 clients | 11.662 | 183.00 | 197.83 | 84.5% |

Across the two boots 124 plain and 146 adaptive deterministic token
sequences matched the corresponding earlier builds, covering 10,594
token IDs. Additional text and image probes matched the plain reference.
Every rank ran the same binary with zero process swap. The operation
streams agreed across the four ranks within each boot. The 15 Hy4.1
CTests, six routing and accumulation tests, four transport and wait
checks and 26 analysis tests passed. Compute Sanitizer reported no
memcheck errors on the kernel or projection suites. Both test worlds
shut down. These are development measurements outside a publication
campaign.

## Measure one client across four ranks

The [dependency trace](hy41_projection.md#locate-waits-on-the-four-ranks)
identified a delay between one step's sampler and the next step's
first gather. A four-way socket test isolated the interaction between
the TCP receive probe and kernel busy polling on the Spark. The
journal reader now uses a non-consuming receive on supported systems
while waiting briefly for the next active tick. This part of the
change affects all models using the scheduler journal.

At the same time, [read the first two selected experts](hy41_projection.md#read-the-selected-experts-while-their-inputs-travel)
on the router stream while the latent activation arrives. A first
serving build applied this to one row. These measurements used base
`a629f38ec83f09f49ba81f27b8e03bfd8fb46b9e`, local source manifest
SHA-256 `88f70636fb4e504dd7684c970ef97498680626c120160da12ebb9eda690f002e`
and binary SHA-256
`379d619a9b93ae9d3c21b7c08bb4c37c61a827934c7f9262dc4e871ab3bff3a9`.

With drafting off, the four code bursts averaged 40.64 and 137.16
engine decode tokens/s at one and eight clients. Cold prefill
medians were 0.200 and 0.350 seconds. All 124 deterministic replies
matched the earlier control, including all 4,980 token IDs. Measured
L2 read misses per GPU were 4.443 and 11.648 GB per step. Sampling
added 9.1% and 6.7% to the respective decode times. The profiled
rates were 165.31 and 186.58 GB/s. Dividing the miss volumes by the
matching unprofiled times gave 180.53 and 199.64 GB/s per GPU.

### Decode with independent reads at attention boundaries

The current build extends the expert reader through four rows.
The [attention tests](hy41_projection.md#isolate-the-graph-edges-on-the-two-readers)
also justified reading the high query and router matrices during
one-row decode. These branches have separate completion dependencies.
All other eligible edges still use programmatic launch. The source
revision is the same base above, with local source manifest SHA-256
`faa3c43dd9f19db59e962f4fb58034255aa5b56d3a2b878707996cf2f7cfe672`
and executable SHA-256
`956bee88ac8c69da5897b0509e462db5cb971915ef97f4d5dd43ab7e74fa95a8`.
The earlier [32-row control](#count-all-rows-in-a-verification-pass)
has manifest and executable prefixes `df46bca1f5cc50cd` and
`d00d930517767630`.

The deployment with adaptive drafting delivered 62.28 and 163.29
engine decode tokens/s over four cold code bursts at one and eight
clients. The earlier rates were 61.95 and 163.08. Cold prefill
medians were 0.201 and 0.387 seconds. The mixed chat, code and math
requests delivered 62.30, 119.97 and 178.83 decode tokens/s at
one, four and eight clients, down 0.4–0.8%. The number of target
rows depends on draft acceptance. One client can use a four-row
graph. The change at a single target row has limited reach here.

The directly profiled adaptive runs delivered 174.79 and 176.65 GB/s
of L2 read misses per GPU, or 3.056 and 1.176 GB per committed
token. The third draft position was attempted 26 times with the
counters and 25 times without at one client. At eight clients
the corresponding row counts were 161 and 163. Avoid extrapolating
unprofiled bandwidth from either pair.

With 23,645 prompt tokens at one client and 19,064 across eight,
the two longer code bursts delivered 64.62 and 237.73 engine
decode tokens/s. Prefill took 9.475 and 7.123 seconds. Separate
cold probes at nominal lengths 512, 2,048, 8,192 and 32,768 took
median prefill times of 0.426, 1.041, 3.488 and 13.198 seconds.
Both trials at every length reported zero cached tokens. The
intermediate shared-stream build took 13.706 seconds at 32K,
which did not recur on the current build.

Disabling drafting gave 40.76 and 135.46 engine decode tokens/s
in the first boot, including all four bursts at each width.
Cold prefill medians were 0.201 and 0.358 seconds. The first and
last eight-client bursts differed by 3.60 tokens/s. Keep both
in the result. Profiling added 9.1% and 7.9% to the matching
single bursts at one and eight clients. Measured L2 read misses
were 4.452 and 11.652 GB per GPU per step. Profiled rates were
166.66 and 183.75 GB/s. Dividing those volumes by the immediately
preceding unprofiled step times gave 182.76 and 199.48 GB/s.
These estimates use one matching pair at each width.

Repeat the two plain executables in reverse order. The second boot
of the changed build averaged 40.88 and 136.44 decode tokens/s.
The second boot of the control averaged 39.22 and 135.53. Pooling
the eight bursts at each width, the control and changed build
delivered 39.20 and 40.82 tokens/s at one client and 135.55 and
135.95 at eight. Use these as diagnostics for individual target
rows. The deployed scheduler selects a different mix of graphs.

## Measure the speculative deployment

Use the [four-rank deployment](../deploy/cluster_hy4.1-flash_bf16_w4.example.json)
with adaptive depth and DFly enabled for decisions about serving.
Measure the engine's committed decode tokens over total step time.
Compare cold prefill separately. In particular, a verified token past
the requested output limit can advance the model's cursor without
increasing delivered throughput. Keep the committed count from the
engine, even when it differs from steps plus draft accepts.

On the first mixed and long-prompt boot the scheduler used one,
two, three and four target rows on 2, 58, 86 and 342 scalar steps.
On the second, shorter boot the counts were 1, 36, 69 and 241.
Only three of 835 scalar replays used the one-row graph. The four
ranks agreed on these counts. The two boots used manifest and
executable prefixes `faa3c43dd9f19db5` and `956bee88ac8c69da`.

Repeat with the control from before the journal and expert changes.
Pair the boots in opposite orders and keep every burst. The plain
one-client improvement of 4.1% corresponded to a change from 61.98
to 62.46 engine decode tokens/s with adaptive drafting, or 0.8%.
The old build committed 792 code tokens over 321 steps averaging
39.807 ms. The new one took 322 steps averaging 39.379 ms. At eight
clients both committed 3,008 tokens over 200 steps, delivering
162.83 and 163.13 tokens/s. Mixed decode changed from 62.90, 120.91
and 179.57 tokens/s at one, four and eight clients to 63.05,
120.46 and 179.39.

For a cold comparison, give the [speculative report](../tools/hy41/spec_report.py)
one or more completed log directories, followed by the same relative
JSON filenames in each. It checks draft accounting and matching
prompt hashes, lengths and completions. Use only unprofiled inputs.
The rate uses the total time of the selected bursts. The acceptance
fractions at later positions use attempts at **that position**.

```bash
python3 tools/hy41/spec_report.py "$before" "$after" --files \
    free1.json free1-{1,2,3}.json free8.json free8-{1,2,3}.json
python3 tools/hy41/spec_report.py "$before" "$after" --files greedy-timed.json
```

### Verify the high-query change under adaptive drafting

Use the [matched speculative experiment](hy41_projection.md#isolate-the-reads-at-the-depths-in-use)
to choose the query read at two through four rows. Keep the TP4
template and scheduling policy fixed. The new executable used
base `a629f38ec83f09f49ba81f27b8e03bfd8fb46b9e`, source manifest
SHA-256 `3887a1ffe3c0a3dbb0ff1c41133862d2f22c900c73592f8f4722dabaaa1811c7`
and binary SHA-256
`5863333ae253b60769db7be8add70dc0ed88de6a637deba116b2becac67e8d7f`.
On all four ranks, the two-, three- and four-row scalar graphs
kept 84 ordinary edges for 42 query reads. The one-row variant
also read the router. Eight-row graphs kept their prior edge policy.

Compare against the original adaptive control before the journal,
expert and attention changes. Both binaries ran two separate boots.
For each width, pool eight code bursts or twelve mixed bursts of
equal output limits across the two boots. The mixed workload uses
chat, code and math. Divide total committed decode tokens by total
engine decode time. Cold prefill is the median in seconds across
the same bursts.

| Workload | Clients | Control decode tok/s | New decode tok/s | Control prefill s | New prefill s |
|---|---:|---:|---:|---:|---:|
| Code | 1 | 61.98 | 62.84 | 0.201 | 0.202 |
| Code | 8 | 162.83 | 162.96 | 0.386 | 0.388 |
| Mixed | 1 | 62.90 | 63.93 | 0.200 | 0.199 |
| Mixed | 4 | 120.91 | 121.26 | 0.284 | 0.285 |
| Mixed | 8 | 179.57 | 180.18 | 0.345 | 0.347 |

The one-client code rate increased on both boots, from 61.95
to 62.93 and from 62.01 to 62.75. Over all eight bursts both builds
committed 792 tokens in 321 steps. Both attempted 321, 283 and
205 drafts by position, accepting 232, 159 and 88. The mean step
fell from 39.807 to 39.263 ms with unchanged aggregate acceptance.
The one-client mixed comparison had identical attempts and accepts
in each boot. At eight clients, code throughput differed by only 0.08%.
The control attempted two more third drafts over 200 steps.
The data provide little evidence of an eight-client speedup.

The two release profiles measured 174.02 and 176.11 GB/s of L2
read misses per GPU at one client and 177.44 and 178.53 at eight.
Their volumes per committed token were 3.062 and 3.022 GB at one
client and 1.177 and 1.186 GB at eight. The unprofiled and profiled
scalar bursts differed by one attempt in the first boot and two in
the second, even with the same number of steps. Keep the sampled
rates separate from the unprofiled throughput above. In a
[separate calibrated comparison](hy41_projection.md#account-for-all-239-exchanges-with-adaptive-drafting)
the trace verified every scalar position and width, yielding
an estimated 189.54 GB/s per GPU for that particular burst.

On the new build, the single long code bursts at one and eight
clients delivered 64.60 and 236.64 engine decode tokens/s after
9.431 and 7.124 seconds of cold prefill. The 32K probe median
was 13.182 seconds. All cold probes reported zero cached tokens.
The two boots matched 146 and 124 deterministic token sequences
against the controls, totaling 10,594 IDs. The separate text and
image replies also matched. Every rank ran the recorded binary
with zero process swap. Operation streams agreed across all four
ranks in each boot.

The 15 Hy4.1 CTests, six routing and accumulation checks, 43 CPU
analysis tests and the programmatic wait audit passed. Compute
Sanitizer found no memcheck errors in the kernel or projection suite.
The journal changes also passed the write transport, fabric serve,
wake and bus self-tests. These are development controls outside a
publication campaign.

Two [calibrated speculative traces](hy41_projection.md#measure-read-misses-in-each-speculative-interval)
at 10 and 20 µs reproduced the one-client estimate on 37 interior
intervals each. They put about 30% of the estimated difference from
streaming in attention and its input projections, and 18% in the
routed experts. The analysis suite now has 46 passing CPU tests,
including rejection of a changed depth at an individual cursor
position even when the aggregate attempt counts agree.
