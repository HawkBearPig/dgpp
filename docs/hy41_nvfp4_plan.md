# Hy4.1-flash with RadixArk NVFP4

## 2026-12-26 checkpoint and placement plan

Use [RadixArk/Hy4.1-flash-NVFP4 at 1e84bce5](https://huggingface.co/RadixArk/Hy4.1-flash-NVFP4/tree/1e84bce5843fd80cb48d9bc0c8cfe9bc1b543be9).
The architecture and text configuration agree with the
[Tencent port](hy41_flash_plan.md). Its 28-shard index declares 253,790
tensors and 226,951,847,044 payload bytes. The new ModelOpt contract
applies to the 41 routed layers. Each of 512 experts per layer has
three projections. A projection stores low-nibble-first E2M1 pairs
in 1,536 by 768 bytes, 1,536 by 96 E4M3 block scales, and scalar FP32
`weight_scale_2` and `input_scale`. Input scales vary across experts.
Keep the checkpoint precision of all other tensors, including the
vision tower, DFly2.1 and attention. Enable lossless BF12 storage
where the existing loader supports it.

Slice gate and up on output rows and down on input columns. Each
rank therefore owns 1,536, 768 or 384 intermediate channels. The K
boundaries align with both 16-value blocks and 64-wide NVFP4 MMA
steps. Keep expert selection, weighted summation, latent reductions,
shared expert, KV pages, rollback and draft scheduling in the same
Hy4.1 session as the original model. Verify prefill and short rows
with an independent numerical reference.

The four Engram tables occupy about 118 GiB in BF16. For one Spark
test local file-backed lookup using the existing n-gram cache and
a bounded gather. For two and four Sparks retain the head-sharded
resident tables. Check the tightest rank at load and after graph
capture. Test direct answers, greedy draft verification, long and
mixed prompts, image input and repeated prefixes before recommending
a deployment. Keep the original Tencent configuration as a regression
control.

## Native loading and execution

The loader checks the root ModelOpt configuration and the header of
every tensor it consumes. The target image stores the four expert
planes without expanding the codes. Rebuild pointers, reciprocal
weight globals and activation maxima after a restore. A scale-only
change invalidates the image even when it lies outside the usual
payload sampling windows. The two activation globals follow the
[ModelOpt NVFP4 MoE implementation](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/quantization/modelopt_quant.py).
Take the maximum input scale over both gate and up across all experts
in a layer. Compute a separate maximum for down. Each block of 16
activations gets its own E4M3 scale relative to this global.

The GPU routes each row to 16 experts. Quantize the latent once per
row, gather it by the compact expert list and launch gate and up
together. Apply the checkpoint's asymmetric SwiGLU clamp and BF16
rounding before quantizing the result. Accumulate down products in
FP32 and fold them in expert ID order. The CUDA graph uses 16-row
tiles for short runs and 128-row tiles from 512 tokens. The last
expert segment bounds activation reads when the graph contains
inactive requests. The resident image retains the rank-local checkpoint
strides. At load or restore the live routed NVFP4 code and scale planes
are reordered once in place. The short and wide kernels read the same
64 by 128 tiles. This needs no second set of weights or change to the
on-disk format.

Four ranks reuse the distributed projections, the overlap between
routing and input preparation, staged attention reads, output
weight preparation and the DFly batch policy. The BF12-specific handoff
between gate/up and down requires the BF12 register layout. NVFP4
uses the quantized activation buffer between the two products.

On one rank the GPU uses the same hash and token history to select
16 table entries per row. A stream-ordered host callback fetches
96 BF16 values per entry through the existing n-gram cache. A single
pinned buffer is reused between layers and graph launches. The GPU
performs the same per-head E4M3 round trip and injection as with
resident tables. The one-node template leaves additional room for
the OS page cache.

## BF16 and FP8 cache layouts

Both checkpoints share the same two cache paths. Each 64-token page
stores one latent vector and 64 BF16 rotary channels per token. A
sparse page also has 128 BF16 index channels per token. With FP8,
the 512 latent values use E4M3 and the page holds a separate array
of 64 FP32 scales. Compute the scale from the absolute maximum of
each normalized latent at append time. This also works for checkpoints
without KV calibration tensors. Draft tokens use a private buffer
and read the target's packed history in place.

For up to 16 query rows at latent width 512, each attention block
quantizes its absorbed queries into registers while the first key tile
is in flight. For wider batches a separate kernel encodes the queries
once for all splits. Both paths use the absolute maximum across all
512 channels of a head. The first asynchronous transfer includes
the row scales. The score combines the scaled FP8 dot product with
the BF16 rotary dot product. Softmax and sink normalization use FP32.

Fold the cached row scales into the probabilities, quantize each
head's 32 weights together and multiply by the transposed E4M3
latents. Accumulate and merge the partial results in FP32. The
compiled GB10 kernels use `QMMA.16832.F32.E4M3.E4M3` for both latent
products and `HMMA.16816.F32.BF16` for the rotary term.

Hy4.1 derives both attention settings from the effective cache
format before the journal handshake. Each rank checks the received
settings against the model. This covers a deployment that sets only
`kv_dtype` and one launched with a command-line override. The other
model families retain their existing attention defaults.

The 512-token window uses eight FP8 splits of up to two 32-key
tiles each. Sparse layers use 32 splits. DFly can append up to seven
local positions to the sparse history. Split boundaries depend on
the visible keys and stay fixed across batch sizes. For the first
64 positions, the merge can combine the one or two live partials
directly. This preserves the order of the denominator sum and the
weighted products.

Window prefill above 16 queries stores the packed probabilities, the
FP8 product scales and the running softmax corrections in the existing
partial workspace. A second grid handles 128 value channels and
16 heads per block, reusing packed V across the two groups of eight
heads. It combines the split results in registers in the same order
as decode. This avoids a round trip through global memory for each
512-channel partial. Narrow windows and sparse attention reuse one
staged latent for QK and PV and store adjacent output pairs directly.

With DFly and image input enabled the 42 layers save 42 × 508
bytes per token on each rank. Including token history, positions,
DFly state and sparse selection history, a token occupies 67,840
bytes with BF16 or 46,504 bytes with FP8. Page tables, scratch and
driver allocations are separate. The pool size is shared by all slots.

## Deployment sizing

The [three RadixArk templates](model_cards/Hy4.1-flash.md) use BF16
KV, eight slots and adaptive verification of up to three drafts.
The table gives the smallest observed host `MemAvailable` across
the ranks during the deployment checks on 128 GB GB10 systems.
The KV columns include the block tables at the same token capacity.

| Sparks | Shared tokens | BF16 KV per rank | FP8 KV per rank | Minimum available with BF16 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 311,296 | 19.67 GiB | 13.48 GiB | 0.76 GiB |
| 2 | 262,144 | 16.56 GiB | 11.35 GiB | 1.01 GiB |
| 4 | 942,080 | 59.52 GiB | 40.80 GiB | 1.22 GiB |

Checks included graph capture, chat, tool use, image history,
concurrent image requests, cancellation and prefix resumption,
and the same greedy prompt alone and beside seven other clients.
All ranks reported zero process swap and matching operation streams.
Another 16,384 BF16 tokens cost about 1.05 GiB per rank including
driver page records. These capacities describe allocated pools.
The checks did not fill an entire pool with a single request.
Other software using shared memory can require smaller pools.

## Verification

Build the release server and the Hy4.1 tests. The focused checks run with
`ctest --test-dir BUILD -R '^(hy41|moe_w4a4_test$)' --output-on-failure`.
The fixture writes packed projections with independent E2M1 nibbles,
nonuniform E4M3 block scales and different scalar calibrations.
The independent [NumPy calculation](../tests/cuda/hy41_reference.py)
unpacks the weights and rounds activations to nearest even.

* The host tests check every rank's gate, up and down slices, including
  TP4's 192-byte code runs and 24-byte scale runs. The tiny checkpoint
  replays cold and restored images. Resident and mapped tables give
  identical residual streams, head inputs and logits.
* The routed calculation matches NumPy exactly for 1 to 155 rows.
  Replicating the small expert bank to exercise the 512-expert, top-16
  mask builder gives exact matches through 8,192 rows, including
  inactive requests and skewed multi-tile experts. CUDA Compute
  Sanitizer reports zero errors under both memcheck and initcheck
  on this test.
* The 13-token independent forward uses explicit expanded K/V
  projections. The engine uses absorbed latent attention. Relative L2
  differences in the three output streams are 0.71%, 2.73% and 4.25%.
  At the vocabulary projection the difference is 4.20%. At position
  seven (zero-based) the two highest logits order tokens 166 and 235
  differently, with margins of 0.0063 in the engine and 0.0115 in
  NumPy. Repeating each layer on identical incoming residuals bounds
  the largest difference at 2.20%. The final projection then agrees
  on all 13 token choices. The tests check each layer at 3%, the full
  NVFP4 chain at 5% and the routed branch exactly. The original BF16
  check retains its 3% bound.
* The attention fixture checks every stored E4M3 code and scale,
  the unchanged rotary and index planes, page forks, interleaved
  requests and graph replay. It compares both window and sparse
  attention with independent CPU products and exact probabilities.
  FP8 relative L2 differences range from 2.06% to 2.80% across
  the tested target and draft cases. These are numerical checks of
  attention output. They do not estimate task accuracy. CUDA
  Compute Sanitizer reports zero errors for the full attention test
  under memcheck, initcheck and synccheck.

### Initial native execution trace

The December 26, 2026 trace and the paired four-node checks used a
release build from `c50f93082a34` with the local Hy4.1 changes.
The server SHA-256 was
`d7da634f8eac84a4e85f2727abc8af3e34d2e57834c2d89570d2f522c4a5b3ee`.
The trace ran separately from the timing probes.

On two ranks an Nsight Systems trace of the RadixArk server with
`--kv-dtype fp8` and CUDA graph node tracing showed both sparse and
window prefill launching `fp8_mla_kernel`. Ten consecutive speculative
decode graph replays on rank zero contained 120 sparse target,
300 window target and 50 draft launches of this kernel. This accounts
for all 42 target and five DFly layers on every step. The trace contained
no BF16 MLA or two-stage BF16 window launches. The prompts had 1,186
and 75 tokens with zero cached tokens. The second generated 40 tokens.
The updated attention test inspects captured graph nodes at one to
four, 16, 17 and 65 target rows. It verifies the conversion and
window value dispatches as well as the native attention kernels.
DFly runs at depths one through seven, including a captured replay
at depth seven. Window tests cover 16, 32 and 64 heads per rank.

On four nodes keep the shipped pool size and adaptive DFly settings.
Start the server once for each format. Run `serve_context_matrix.py`
with the same tag and the 0 and 32,768 buckets, then `timed_load.py`
with one and eight clients, 128 output tokens and three repetitions.
Check the prompt hashes and zero cached tokens on the first request
in each bucket. On the 32,259-token document, FP8 took less time per
pass but needed 103 passes to emit the same token count that BF16
emitted in 99. The short counting prompt went the other way, with
106 FP8 passes and 119 BF16 passes. These checks explain why cache
size and kernel timings alone cannot predict speculative throughput.
Use the [campaign method](benchmarks.md#workload-and-timing) for
published serving results.

### Matched attention work on GB10

The follow-up compared the attention stage on one GB10 at the local
head counts for one, two and four ranks. It starts at absorbed BF16
queries and ends after the normalized value reduction. The timing
includes query conversion, both matrix products, the rotary term,
softmax, sink normalization and the split merge. It excludes index
selection, surrounding projections, expert layers and communications.

Build the standalone diagnostic in a Release tree. Run the attention
test first to check the results against the CPU oracle. The argument
selects the local head counts and does not launch a distributed world.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target hy41_attention_test hy41_kv_bench
build/hy41_attention_test
for ranks in 1 2 4; do
    build/hy41_kv_bench "$ranks"
done
```

Generate the same BF16 queries and token positions for both formats.
For the latent cache, generate E4M3 values with a positive per-token
scale and form the corresponding BF16 cache by rounding the scaled
values. Keep rotary data in BF16. Replay CUDA graphs over separate
cache images, alternating format order, discard two warmups and take
the median of ten samples. Include a small working set to check reuse
and another larger than L2 to check streaming. The four-rank geometry
used three independent sweeps. The other two used one sweep each.

The `hy41_kv_bench` executable had SHA-256
`acdfc8db9621468550114a1e87ce9e52a036c46d423e955f01b52a185b8aa58e`.
The following streaming measurements use 32,768 preceding positions,
16 local window heads, eight sparse heads and identical key indices.
Times are microseconds per attention invocation. The first four rows
cover a scalar target and verification of one to three proposals.

| Query rows | Window BF16 | Window FP8 | Sparse BF16 | Sparse FP8 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 8.22 | 6.77 | 19.05 | 13.95 |
| 2 | 9.18 | 7.04 | 19.45 | 14.25 |
| 3 | 11.18 | 8.31 | 19.91 | 14.61 |
| 4 | 14.17 | 9.47 | 24.18 | 18.07 |

In the initial diagnostic, the two-row window took 10.87 µs with four splits and a
separate query encoder. Supplying the already-encoded query reduced
that to 9.48 µs. Moving conversion into attention, overlapping scale
loads, doubling the split count and writing output pairs directly
brought the complete stage to 7.76 µs in that harness. The standalone
tool measured 7.04 µs in the same case. For 128-row prefill the revised
window took 166.47 µs against 178.12 µs with BF16.

The 92 cases covered window and sparse attention with 128 and 32,768
preceding positions at all three head counts, and window batches of
8, 16, 32 and 128 rows. The four-rank geometry also covered 41
preceding positions, reused cache images and DFly depths 1, 2, 3
and 7. FP8 had a lower median in every case. The reused single-row
32K window measured 6.48 versus 6.52 µs. BF16 won one of its three
sweeps. Treat that case as a tie for practical purposes.

### Speculative service comparison

The December 26 four-rank follow-up ran a Release build at
`c50f93082a34` plus the Hy4.1 working changes. The server SHA-256
was `5b580f83c1d397d16f28a01f56e0a6d1836cd6c03fc8c051f91e1ea462b2c637`.
Both formats used the same 942,080-token pool, eight slots, adaptive
DFly with maximum depth three, and identical prompts. Every rank
reported the expected binary, cache and attention formats, zero
process swap and matching operation streams. These are diagnostic
comparisons outside the published benchmark campaign. The same binary
passed generation, arithmetic, tool calling and sampling checks with
FP8 on one and two nodes. Cold prefill for 2,035 and 8,226 tokens
took 2.75 and 10.13 seconds on one node, and 1.31 and 4.87 seconds on
two nodes. Both runs used the example pool sizes with zero process swap.

For the two context probes, report the first cold prefill separately
and the median over three generations of 255 engine decode tokens.
Check the engine counters rather than including prompt or queue time
in the throughput. The 32K bucket has 32,259 actual prompt tokens.

| Prompt | KV | Cold prefill (s) | Passes | ms/pass | Decode tokens/s |
| --- | --- | ---: | ---: | ---: | ---: |
| 41 tokens | BF16 | 0.129 | 119 | 25.94 | 82.62 |
| 41 tokens | FP8 | 0.127 | 108 | 26.58 | 88.83 |
| 32K bucket | BF16 | 11.852 | 99 | 28.44 | 90.58 |
| 32K bucket | FP8 | 11.032 | 109 | 27.88 | 83.90 |

On the long document the FP8 run saved about 55 ms over the first
99 passes at its average pass cost. Ten extra passes cost about
279 ms. The generated answers diverged after a shared prefix of
246 characters. The short prompt favored FP8 even though the average
pass took longer. The mixed 128-token probe gave 79.05 and 72.43
decode tokens/s at one client and 228.52 and 226.41 aggregate at
eight clients for BF16 and FP8 respectively.

To check how much this depends on the document, use prompt indices
8 through 15 in each of the five `serve_load.py` classes, interleaved
by index, greedy with thinking off, one client and a 128-token cap.
All 40 requests had zero cached input tokens. Both formats produced
5,080 engine decode tokens. FP8 took 2,272 passes and averaged 84.73
decode tokens/s. BF16 took 2,281 passes and averaged 84.37. Resampling
paired prompts within class 10,000 times gave a 95% interval from
−1.7% to +2.7% for the relative throughput change. This interval
measures sensitivity to the prompt mix.

A control with the same optimizations and the previous four window
splits reproduced all six original FP8 context responses byte for
byte. It used 103 passes on the document, but took 2,299 passes on
the 40 requests, averaging 84.07 decode tokens/s. The control SHA-256
was `31a5a1deec6a67ff0eb546229eb681062bb4338bf62f9bfdc1956487cb9fe895`.
Eight splits improve the common narrow verification shapes, particularly
two and three rows. Changing the partition also changes rounding,
generated text and draft acceptance. The measured benefit on a fixed
set of attention inputs does not predict the winner on a single answer.

### Greedy speculative acceptance on four ranks

The December 27 investigation held target weights, attention, KV format
and the three DFly proposals fixed within each comparison. The policy
changes the number of target rows to compute. The target still decides
every output token. This path requires adaptive per-request scheduling,
one greedy request on the scalar graph and a valid preceding draft.
Sampled requests, the initial eager draft, packed verification, TP1,
TP2 and the Tencent checkpoint retain their previous schedules.

Two FP8 diagnostics on the same base revision recorded all 9,390
decode positions of 82 replies. The first alternated ordinary verification
with a one-row replay that still drafted all three tokens at each cursor.
The second recorded scores across the entire vocabulary. The four ranks
agreed on the observations. The paired transcripts and IDs matched and
the two paths agreed on proposals and scores at every shared cursor.
The diagnostic SHA-256 prefixes were `132360889250` and `ca51afe330ba`.
Exclude forced replays from throughput comparisons.

* The 40 calibration prompts used indices 0–7 and a 96-token limit.
  The 40 comparison prompts used indices 8–15 and a 128-token limit.
  The two context prompts used the server default for thinking. The
  other 80 prompts disabled thinking. Only the calibration prompts
  contributed to the fitted coefficients.
* For each request subtract the sum of timed verification intervals
  from the engine decode time. Divide this residual by the pass count
  and add it to each interval to account for the unmeasured draft tail
  and host work. Median estimates for one through four rows were
  22.74, 24.33, 26.43 and 28.68 ms. A one-row graph also pays for DFly.
  The previous scheduling model charged 4.2 ms per additional row.
* Comparing only the best score on each shard overstated the actual
  margin by more than 0.065 on 12,360 of 15,120 draft positions in
  the comparison set. This includes all three proposals at each cursor
  after the initial pick. The two best tokens can be on the same rank.
* On the 32K document, the old policy left 33 matching proposals
  unchecked. Always verifying three drafts reduced 109 passes to 94
  in replay. On the 40 comparison prompts it increased the estimated
  cost from 59.86 to 62.31 seconds. A separate live depth-four control
  on 20 calibration prompts reduced passes from 835 to 772. Mean time
  per pass rose from 26.50 to 29.12 ms and decode fell from 85.85 to
  84.50 tokens/s. Depth four also changes the correction kernel and
  scheduling path. These measurements apply to the tested implementation.

The [vocabulary reduction](../src/models/hy41/dfly.cu) keeps the same
BF16 winner and low-ID tie rule. Each rank also accumulates the other
tokens' exponential mass relative to that winner, the runner-up score,
and the winner and strongest competitor before correction. The rank
publishes eight BF16 words including the three token digits. The same
four-rank exchange carries all 32 words. Its previous size was 36.
The only new rounding of the mass occurs once per shard before the fold.

The [verification policy](../src/models/hy41/verify.hpp) fits a
conditional logistic model from the confidence logit, corrected margin,
log odds against all other tokens and the uncorrected margin. A later
proposal supplies a label only when all earlier proposals matched. The
last target pick can label one unverified draft at no extra GPU cost.
The host snapshots predicted IDs and probabilities before launch because
the next graph can overwrite the pinned mirror before the verdict is
collected. The feedback belongs to the request and resets on slot reuse.

To reproduce the cursor checks, build `hy41_spec_positions` and launch
it alone with the four-rank NVFP4 template, FP8 KV and prefix cache
disabled. Use the same log directory for the JSON and rank logs.
Stop the world between collection and analysis.

```sh
python3 tools/hy41/spec_positions.py run 127.0.0.1 18742 "$log/positions.json" --nvfp4
python3 tools/hy41/spec_positions.py analyze "$log" --nvfp4
```

The analyzer reproduces the two feedback histories independently.
They can choose different depths at the same cursor because the
one-row replay has seen a different sequence of target bonuses.
The oracle uses future matches and fixed graph prices. Its cost is a
bound for those prices only.

The updated diagnostic (SHA-256 prefix `4e215dc93aac`) repeated the
80 pairs without the context probes. All four ranks agreed on the
traces. The 8,880 one-row observations matched the previous draft IDs,
confidence logits, shard margins and target tokens. Replaying the two
feedback histories reproduced all 3,927 ordinary passes. On the 40
comparison prompts, the mean squared probability error (Brier score)
fell from 0.12842 to 0.11819 across 11,142 conditional predictions.
This compares the fixed predictors without feedback at the same
cursors, omitting the first draft and reserving the last target pick.
The number of matching proposals skipped on the ordinary paths fell
from 216 to 169. The diagnostic checked one extra rejected proposal
on prose index eight compared with the uninstrumented run. The pass
count and text matched. Use the uninstrumented counts below.

At the fixed graph prices, the 40 comparison paths cost 59.35
seconds. Choosing the best depth with advance knowledge of every
match costs 54.34 seconds. That leaves at most 8.4% of modeled
time recoverable through depth choice alone on those paths.
Changing the draft tokens or graph costs changes this bound.

### Pricing extra verification rows

The first candidate maximized the estimated rate for the current
pass. It saved passes on both caches but checked more poor guesses.
A low predicted token count on a difficult pass made an additional
row look inexpensive. The second candidate values each extra row in
terms of the progress the same request could make in another pass.
It divides recent tokens per pass by the price of a one-row graph.
It also retains 99% of the previous logit adjustment at each update,
up from 95%. These two changes were tested together. Each update
adds 0.1 times the sum of observed matches minus their probabilities.
Keep the second policy for the combination of throughput and acceptance.

The table uses one client and the same 40 cold comparison prompts.
Each row pools 5,080 engine decode tokens over engine decode time.
Cold prefill is the median per request. Acceptance divides accepted
drafts by all checked drafts, including rejected suffixes.

| KV | Policy | Passes | Accepted | Rejected | Acceptance | Decode tokens/s | Cold prefill (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP8 | Previous | 2,272 | 2,808 | 1,541 | 64.57% | 84.73 | 0.1304 |
| FP8 | Current pass | 2,221 | 2,859 | 1,832 | 60.95% | 85.69 | 0.1289 |
| FP8 | Reply progress | 2,249 | 2,831 | 1,532 | 64.89% | 85.73 | 0.1271 |
| BF16 | Previous | 2,281 | 2,799 | 1,573 | 64.02% | 84.37 | 0.1296 |
| BF16 | Current pass | 2,232 | 2,848 | 1,823 | 60.97% | 85.08 | 0.1288 |
| BF16 | Reply progress | 2,265 | 2,815 | 1,533 | 64.74% | 84.98 | 0.1279 |

The second candidate improved throughput by 1.18% with FP8 and
0.72% with BF16 over the previous server. The respective 95% paired
prompt resampling intervals were +0.57 to +1.81% and +0.25 to +1.17%.
They measure sensitivity to prompt composition. These prompts informed
the follow-up comparison of scheduling rules. The small difference
in rate between the two candidates does not establish a speed advantage
for either one.

For a separate FP8 check, leave thinking at the server default and
use 20 new prompts, four per class, capped at 160 tokens each. The
new policy reproduced all 20 greedy responses. For 3,180 decode
tokens it needed 1,385 passes instead of 1,413. Throughput rose
from 86.10 to 87.02 tokens/s. Median cold prefill was 0.130 and
0.132 seconds respectively. The paired resampling interval for
throughput change was −0.06% to +2.24%. Accepted drafts increased
from 1,767 to 1,795, while rejected checks increased from 688 to
821. This brought acceptance per check down from 71.98% to 68.62%.
More accepted drafts per pass can coexist with lower precision.

The two context probes and the mixed workload used the same procedure
as the December 26 comparison. All 40 comparison replies, six context
replies and 27 mixed replies matched the previous text within each
cache format. The context rows show medians of three decode runs and
the first cold prefill. Mixed throughput is the median of three runs
per concurrency. Timing excludes prefill and queueing.

| KV | Prompt | Passes before → after | Decode tokens/s before → after | Cold prefill (s) before → after |
| --- | --- | ---: | ---: | ---: |
| FP8 | 41 tokens | 108 → 106 | 88.83 → 89.96 | 0.127 → 0.128 |
| FP8 | 32,259 tokens | 109 → 101 | 83.90 → 88.69 | 11.032 → 10.978 |
| BF16 | 41 tokens | 119 → 118 | 82.62 → 80.95 | 0.129 → 0.126 |
| BF16 | 32,259 tokens | 99 → 94 | 90.58 → 93.08 | 11.852 → 11.459 |

| KV | Clients | Mixed decode tokens/s before → after |
| --- | ---: | ---: |
| FP8 | 1 | 72.43 → 72.91 |
| FP8 | 8 | 226.41 → 225.39 |
| BF16 | 1 | 79.05 → 78.33 |
| BF16 | 8 | 228.52 → 227.33 |

On the short BF16 prompt the average pass rose from 25.94 to
26.70 ms. The one saved pass could not cover the increase. Both
eight-client medians fell by about half a percent. The policy only
affects scalar steps, including the end of a draining batch.

The candidate servers used `c50f93082a34` with working changes.
Their SHA-256 hashes were
`3c6801404107d1567ec839d41c571be5bde78fd8c37406fea7528b5296fd7163`
for current-pass pricing and
`f486a4765ab99e44f98afff340a9b2c21555495c25ec98a67531b1ebe2962121`
for reply progress. Each world ran alone with matching executables,
zero process swap on all ranks and identical operation streams.
These measurements precede a guard for custom zero base prices.
All runs used the template's positive base price of 26 ms.

After adding the guard, a fresh FP8 boot ran the 40 comparison
prompts first. The server SHA-256 was
`f41e3ebec966bd580994a8d937eadc44691ec2cb0aaad6110899e65e3330ec87`.
It reproduced all 40 replies and 2,249 passes. The 2,831 accepted
drafts and 1,533 rejected checks matched the diagnostic run. Decode
was 85.76 tokens/s with 64.87% acceptance and median cold prefill
of 0.1284 seconds. This is a repeat on the same prompts.

### Separating verification cost from the path through the reply

On 2026-12-27 we repeated the 32K probe with the four-rank RadixArk
template, one greedy client and adaptive DFly at maximum depth three.
The context generator used tag `radixkv`, seed 20260922 and a 32,768
token bucket. Of 256 output tokens, the first came from prefill and
255 came from decode. The two continuations first differed at decoded
token 60. Both draft heads made the same first proposal up to and
including that point.

To isolate the change, record a natural adaptive request followed by
the same request with one target row per pass and prefix caching off.
The latter gives all three proposals at every cursor. In the opposite
format, observe the real target choice but advance by the recorded
token. Recompute depth, bonus, acceptance feedback and progress on
that history. Require the simulation to reconstruct the exact live
schedule in the original format before using its counterfactual.

| Fixed history | BF16 first proposals matching history | FP8 first proposals matching history | Simulated passes with BF16 / FP8 proposals |
|---|---:|---:|---:|
| BF16 | 207 / 255 | 208 / 255 | 94 / 94 |
| FP8 | 193 / 255 | 193 / 255 | 101 / 101 |

The opposite target disagreed with 12 of 255 recorded tokens in each
direction. In the second control we also fixed the rejected proposals,
verification widths, advances and bonus tokens. Each deployment ran
the FP8, BF16, BF16, FP8 histories twice in that order. The first
prefill was cold and the others reused 32,258 tokens. Decode timing
excludes prefill. All four ranks agreed on each observation. Every
observed draft triple matched the corresponding scalar run on that
history. Real target decisions matched every original pass in the
same format and differed on 12 passes in the opposite format.

| Fixed work | BF16 median decode ms | FP8 median decode ms | FP8 time saved |
|---|---:|---:|---:|
| 94 passes from BF16 | 2,663.1 | 2,625.3 | 37.8 ms |
| 101 passes from FP8 | 2,827.0 | 2,796.8 | 30.2 ms |

These timings include diagnostic hooks. They isolate the cost of the
same work. The 164–172 ms difference between schedules outweighed the
FP8 saving on this document. Changing the cache precision can change
the reply and hence the difficulty of predicting its continuation.
This experiment does not establish a general accuracy difference.

Only the `hy41_spec_positions` diagnostic target accepts these inputs.
For the scalar control set `DGPP_HY41_REPLAY` to the output of
`python3 tools/hy41/spec_crossover.py tokens "$natural"` on every
rank. Use `compare "$natural" "$forced"` on the resulting log directories.
For fixed passes set `DGPP_HY41_REPLAY_PASSES` from
`passes "$fp8" "$bf16" "$bf16" "$fp8"`. Run
`verify-passes "$replay" "$fp8" "$bf16" "$bf16" "$fp8"` to check
the operation streams, advances and target choices against the source
histories. On the FP8 deployment add
`--scalar "$fp8" "$fp8_on_bf16" "$fp8_on_bf16" "$fp8"` to compare
the observed proposals to those made on the same history in FP8.
For BF16 use the BF16 scalar controls in the same history order.
Compare request hashes, output text and engine counts separately.
Forced replies are excluded from service measurements.

### Packing the routed weights

Nsight Systems node tracing on the FP8 request found 43 four-row,
27 three-row and 31 two-row passes. Across 41 layers on rank zero,
four-row gate/up kernels ran for 7.48 ms and down kernels for 2.87 ms
per pass. Kernel durations overlap with other work. The two-row
figures were 4.36 and 1.74 ms. In isolated CUDA graphs with four
rows and 46 active experts, adjacent gate/up code tiles raised
effective weight bandwidth from 175 to 192 GB/s. Reordering only
scales gave 183 versus 167 GB/s in its own pair. Reordering both
gave 206 versus 175 GB/s. Down went from 202 to 210 GB/s. These are
logical bytes divided by kernel time, independent of counter-based
DRAM bandwidth.

The shared W4A4 packer uses a block per 64 rows and up to 48 KiB of
shared memory. It preserves the exact values and the reduction order.
The 16-row kernel reads a consecutive tile, and the wide prefill
kernel reads two adjacent groups of 64 rows. The generic grouped
path retains the checkpoint layout. GPU tests compared both launch
heights to the original grouped arithmetic for local intermediate
widths 1,536, 768 and 384 in both directions. Memcheck and racecheck
reported no errors.
The [Qwen and GLM experiment](experiments/nvfp4-expert-layout.md)
tests a different order for kernels using BF16 activations.

| Natural four-rank probe | Engine decode tokens/s before → after | Cold prefill seconds before → after |
|---|---:|---:|
| FP8, 32,259 tokens | 88.69 → 91.33 | 10.978 → 10.953 |
| BF16, 32,259 tokens | 93.08 → 96.06 | 11.459 → 11.431 |
| FP8, 40 comparison prompts | 85.73 → 88.23 | 0.1271 → 0.1239 |
| BF16, 40 comparison prompts | 84.98 → 87.62 | 0.1279 → 0.1235 |

The context probe reports median decode over three requests and
prefill on the cold request. The 40 prompts report total decoded
tokens divided by engine step time and median cold prefill. Within
each format the outputs and pass counts remained identical. All 40
requests ran faster in each format. The original 32K case still
favored BF16 by 4.73 tokens/s.

Seven additional cold 32K documents used tags `cross0` through
`cross6` and seeds 20260923 through 20260929. FP8 took 673 passes
and decoded at 94.59 tokens/s, BF16 took 661 and decoded at 95.30.
Median cold prefill was 10.898 and 11.348 seconds respectively.
The paired 95% bootstrap interval for relative FP8 throughput was
−4.67% to +3.21% (10,000 resamples, seed 32768). This small sample
leaves the sign uncertain. These are diagnostics outside the campaign.

Measurements used local changes over
`c50f93082a34bd4072358d8bce0f23c11fdf00c3`. Worlds ran separately
with zero process swap, matching rank executables and identical
operation streams. The baseline used the reply-progress binary above
and the profile used its guarded build. The packed natural probe used
`a8fa0b583645ada38f4997077b3a9095513778a23ab9361d300fc5ae5b2037f7`.
The first BF16 recorder used
`31b3daf743f902f9f90983391404beef3a46effc2e33fdf3167ef07c241d2e1b`,
the FP8 recorder and scalar crossovers used
`4588482d053a31ec46454f196dfa48b8808aacc48c60ed4f6d569750ed14a480`,
and fixed passes and an FP8 scalar repeat used
`fed07bf9e57ebac63efc2b557d969b97e553fb3143e969cbd32a2cde85b2e7ae`.

After rebuilding with the diagnostic hooks excluded from the server,
we ran the natural context check in reverse deployment order. Binary
`23d161bfec0f4a875d28f89e5165e4eacac74af78eaf03b3a8c852c20955f6bf`
reproduced every reply and pass count in its respective format. On
the 32K probe BF16 reached 95.98 decode tokens/s with 11.364 seconds
of cold prefill. FP8 reached 91.34 with 10.957 seconds of cold prefill.

### Full checkpoint comparison

On the raw prompt `The capital of France is`, NumPy with expanded K/V
projections and the two- and four-rank BF16-cache servers chose token
5586. One rank chose token 15641 (` Paris`). All five of the leading
tokens in the one-rank calculation were in NumPy's top five. The
one-rank result repeated with the original Engram files in place of
the SSD cache and with the assistant disabled.

Replaying each of the 42 layers with the same input streams gave
a maximum relative L2 difference of 3.18% at layer 30 (zero-based).
There the attention residual differed by 0.25% and the normalized
expert input differed by 0.44%. Feeding the same post-attention
residual and expert input to both calculations reduced the layer
difference to 0.028%. In layers 30 through 41 four token/layer
pairs differed by one selected expert. The router score margins were
below 0.0008. Replaying the router on identical inputs matched all
60 route sets. Recomputing the vocabulary projection from the
native final residuals gave relative L2 error 0.00033% and matched
all five token choices. This comparison shows how small differences
accumulate across quantized layers. It does not establish identical
text across tensor-parallel layouts.
