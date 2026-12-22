# DeepSeek V4.1 Flash 1214 on four Sparks

Spark-DS41F still leads on the matched workload. DGPP's largest
improvements were at eight clients and on uncached prompts over 500K.
The standard five-class decode benchmark gives a higher number than
Sonar on all three DGPP builds, particularly on code and JSON.

## Matching the workloads

The [December 17 DGPP campaign](../model_cards/DeepSeek-V4.1-Flash-1214.md#four-node-performance)
used five classes of prompt. The geometric means of the class medians
were 103.32, 149.04, 184.16 and 257.69 **engine decode tokens/s** at
1, 2, 4 and 8 clients. Cold engine prefill took 0.299, 0.512, 1.056 and
3.444 seconds at 512, 2K, 8K and 32K. The class medians ranged from
73.7 to 143.9 tokens/s at one client.

Spark-DS41F's [December 21 release][release] measures a different
quantity. Sonar counts tokens delivered in a fixed wall-clock window,
including the prefills of new requests. Its [single-client][c1] and
[eight-client][c8] results use 256 short prompts, greedy decoding and
256 output tokens per request. Its [cold prompts][cold] are Python
standard-library source and its clock runs until the first streamed
token. The raw suite uses four GB10s in a ring with 64 KiB host pages.
The [switched run][switched] uses 4 KiB pages like this DGPP cluster.
The switched notes give a greedy single-client result. The reported
eight-client number there uses sampling, so it cannot fill the greedy
eight-client cell.

Both use the 1214 checkpoint. Comparing the Hugging Face trees at
[DGPP's snapshot][dgpp-hf] and [Spark-DS41F's snapshot][spark-hf]
gave identical Git object IDs for all 48 safetensors shards, tokenizer,
configuration and remaining files except the model README. The
inference paths can still give different answers and draft acceptance.

## December 22 results

We ran three comparisons on the same four switched GB10s with
4 KiB pages, eight slots and 1,048,576 tokens of cache capacity. Each
used a fresh boot of the unmodified four-rank deployment. The first
included direct Engram reads and progress weighting limited to bursts.
The second also shared index keys between queries, increased the number
of queries selected together and shortened draft blocks in large batches.
The third added grouped index selection, larger attention staging,
cuBLASLt projections and paired FP8 conversion.
The tables in this section stop at that build. Later scorer and shared
expert changes have [targeted measurements](#follow-up-probes) only.

### Engine decode tokens per second

The standard rows use the geometric mean of the five class medians.
The Sonar rows use the token and time deltas across ten windows on a
continuously replenished queue. Spark-DS41F reports delivery rates for
that workload. Its records do not include DGPP's decode clock.

| Workload and build | 1 client | 2 clients | 4 clients | 8 clients |
|---|---:|---:|---:|---:|
| Standard, December 17 | 103.32 | 149.04 | 184.16 | 257.69 |
| Standard, first run | 104.86 | 151.22 | 185.34 | 260.04 |
| Standard, second run | 104.54 | 151.32 | 189.43 | 264.85 |
| Standard, third run | 105.27 | 152.07 | 188.81 | 264.38 |
| Sonar, first run | 81.09 | — | — | 196.09 |
| Sonar, second run | 80.92 | — | — | 203.00 |
| Sonar, third run | 81.96 | — | — | 204.50 |

The eight-client Sonar gain came from shorter steps. The average fell
from 83.46 to 79.69 to 79.02 ms while the number of tokens per step
dipped from 16.37 to 16.18 to 16.16. One client held at 2.36 tokens
per step. The third build took 28.81 ms per step, down from 29.21 ms
on the second. The small changes between those two runs are within
the variation in delivery rates below.

The third run's standard class medians show how much the prompt matters.

| Class | 1 client | 2 clients | 4 clients | 8 clients |
|---|---:|---:|---:|---:|
| Prose | 75.43 | 109.62 | 147.31 | 208.03 |
| Code | 118.44 | 161.57 | 198.41 | 292.27 |
| JSON | 146.91 | 212.81 | 238.46 | 335.18 |
| Math | 127.39 | 189.88 | 215.85 | 286.07 |
| Chat | 77.32 | 113.64 | 159.52 | 221.57 |

### Standard cold engine prefill in seconds

| Build | 512 | 2K | 8K | 32K |
|---|---:|---:|---:|---:|
| December 17 | 0.299 | 0.512 | 1.056 | 3.444 |
| First run | 0.302 | 0.534 | 1.141 | 3.942 |
| Second run | 0.300 | 0.521 | 1.110 | 3.611 |
| Third run | 0.298 | 0.504 | 1.102 | 3.392 |

These GSM8K prompts differ from Sonar’s Python source documents.
At 32K the third run was 6.1% faster than the second and 1.5% faster
than December 17. At 8K it still took 46 ms longer than December 17.

### Sonar service-level throughput in tokens per second

This table includes prefill and queueing. The ± values give Sonar's
95% half-width over ten 30-second windows within a run. They do not
measure variation across boots or clusters.

| Deployment | 1 client | 8 clients |
|---|---:|---:|
| DGPP switched, first run | 78.53 ± 2.00 | 180.49 ± 2.69 |
| DGPP switched, second run | 78.38 ± 1.94 | 187.13 ± 2.12 |
| DGPP switched, third run | 79.39 ± 2.20 | 188.53 ± 1.43 |
| [Spark-DS41F switched][switched] | 86.39 | — |
| Spark-DS41F ring, [one][c1] and [eight][c8] | 90.05 ± 2.76 | 198.58 ± 1.06 |

DGPP was 8.1% below Spark-DS41F at one client on comparable switched
hosts. Against the ring results it was 11.8% below at one client and
5.1% below at eight. No greedy eight-client comparison on the same
topology is available. The Spark numbers come from the published runs.
We did not run their server on the DGPP hosts.

### Development service-level throughput in tokens per second

For an additional check against the original DGPP binary we counted
deliveries from 22.5 to 112.5 seconds after load started. This is the
control's whole measurement window and a slice of the longer runs,
including part of their warmup. All use the same seeded request order
at each concurrency. The preceding probes differed. Use the full
300-second windows above for comparisons with Spark-DS41F.

| Build | 1 client | 8 clients |
|---|---:|---:|
| Mapped control | 75.32 | 169.17 |
| First run | 76.61 | 176.21 |
| Second run | 76.38 | 182.50 |
| Third run | 76.93 | 186.71 |

### Sonar cold prefill and time to first token in seconds

Each row takes the median of three uncached prompts. Engine prefill
excludes tokenization, request handling and stream delivery. Compare
time to first token (TTFT) between implementations.

| Target | First engine | Second engine | Third engine | Reduction since second |
|---|---:|---:|---:|---:|
| 32K | 3.591 | 3.587 | 3.315 | 7.6% |
| 128K | 14.772 | 14.908 | 12.280 | 17.6% |
| 256K | 32.366 | 31.113 | 25.100 | 19.3% |
| 512K | 74.834 | 68.469 | 52.888 | 22.8% |
| 1M | 184.462 | 148.868 | 110.311 | 25.9% |

The third run saved another 38.6 seconds at 1M and 15.6 seconds at
512K. Relative to the first run, the reductions were 40.2% and 29.3%.
The three 1M documents contained 994,697, 998,835 and 1,004,733 tokens.

| Target | First TTFT | Second TTFT | Third TTFT | [Spark ring TTFT][cold] | Third / Spark |
|---|---:|---:|---:|---:|---:|
| 32K | 3.617 | 3.614 | 3.335 | 2.373 | 1.41× |
| 128K | 14.856 | 14.981 | 12.388 | 8.779 | 1.41× |
| 256K | 32.498 | 31.238 | 25.262 | 17.287 | 1.46× |
| 512K | 75.131 | 68.750 | 53.172 | 34.974 | 1.52× |
| 1M | 184.983 | 149.364 | 110.837 | 70.256 | 1.58× |

At 1M the time to first token fell from 2.13 to 1.58 times the
Spark-DS41F result. The remaining gap is 40.6 seconds. Only about
half a second separates DGPP's own engine and client times at 1M.

### Checks

All three runs reproduced all 225 standard greedy replies from December 17
at their respective concurrencies. The prompt hashes, input lengths,
text, output lengths, finish reasons and HTTP statuses matched. All
nine API checks passed. We did not rerun the task accuracy suite or
compare generated text against Spark-DS41F.

The third Sonar run's 112 requests at one client and 269 at eight
matched the reference queue in order, prompt ID, prompt length and
output length up to the end of the shorter run. All 15 cold input
lengths matched the release records by size and repeat. The three DGPP
builds returned the same first token for each document. The second
and third runs also matched on all 12 standard cold replies. All 27 cold
probes per run, including the 12 standard prompts, had zero cached
tokens. Cold here refers to the prompt cache. Host file pages can be
resident.

All 17 targeted CTest suites passed on the third build. These included
the CUDA tests for attention, indexing, quantization and projections,
the model, loader, tensor parallelism and engine tests, and the
scheduling and campaign checks.

## What the implementation suggested

Spark-DS41F overlaps [direct reads][reader] of disk-backed Engram rows
with GPU work. DGPP already has a bounded reader for the two-rank
EXL3 pack. The native four-rank path used memory-mapped gathers.
Each rank reads six rows per token from each of two tables. The GPU
trace showed long stalls during large mapped gathers even with zero
process swap. This led to a controlled test of the reader on the local
four-rank tables.

The reader coalesces repeated 4 KiB pages, issues asynchronous direct
reads, reuses resident scale pages and puts each result back in token
order. It keeps the ordinary mapping for fewer than 512 tokens, original
checkpoint mappings and unsupported I/O. Decode retains its original
read path. A loader test compares all bytes with the mapped gather across
the threshold, repeated IDs, disjoint ranges and a short final page.

### Development comparison of cold engine prefill in seconds

| Change | GSM8K 8K | GSM8K 32K | Sonar 32K | Sonar 128K |
|---|---:|---:|---:|---:|
| Mapped control | 1.276 | 7.193 | 6.133 | 24.331 |
| Direct reads | 1.316 | 3.632 | 3.521 | 14.700 |
| Also split the expert work and use five drafts | 1.293 | 3.591 | 3.487 | 14.794 |

These are three-prompt medians on separate fresh boots in the same
probe order. The six Sonar prompts had identical hashes, lengths and
first tokens across boots. All cold probes had zero cached tokens.
The 32K control was much slower here than on December 17. Direct reads
cut the paired Sonar times by 43% and 40% and brought the 32K GSM8K
result close to the earlier campaign. The 8K median increased by 40 ms.
The benefit is most apparent under pressure on the host page cache.

The [Spark-DS41F prefill experiments][switched] split the feed-forward
work between two blocks. DGPP already splits attention. Pipelining the
first block's expert gather with the second block's attention and its
output transfer with the second block's experts gave little change.
The two independent expert passes cost weight reuse. We kept one
expert pass per layer.

Spark-DS41F's [down projection][ticket] goes further. Each group of
output columns uses an FP32 accumulator in L2. Tickets enforce expert
order and the shared expert is added last. DGPP materializes six
routed BF16 rows per token and rereads them to accumulate in order.
At 33,792 tokens and width 5,120 those routed rows alone occupy 1.93 GiB
per layer per rank. A fused kernel would have to preserve the BF16
rounding before addition, including the independent shared contribution.

We tested that idea in isolation on DGPP's 64 × 128 down projection.
Persistent thread blocks took tiles in ascending expert order. Each
warp rounded its outputs to BF16 and waited for the previous expert's
ticket before adding to an FP32 accumulator. We tried 128, 256 and 512
columns at a time with six distinct routes per token. All outputs
matched the separate projection and reduction bit for bit.

| Rows | Separate kernels, ms | Best fused, ms | Columns |
|---:|---:|---:|---:|
| 8,192 | 8.44 | 7.79 | 256 |
| 16,896 | 15.39 | 17.10 | 256 |
| 33,792 | 28.58 | 38.51 | 512 |

A 256-column accumulator grows from 8 to 33 MiB across these sizes.
Small bands require more passes over the inputs. The prototype helped
the smallest case and lost at the shipped chunk size, so we kept the
separate kernels. Spark-DS41F uses a different tile and chunk size.

The [release kernels][release] also use packed FP4 shared memory for
prefill, wider 128 × 384 gate and up tiles, 128 × 256 down tiles and
MXFP8 sparse attention. They unpack small decode tiles in shared memory
instead. A profile of DGPP placed the expert projections at the top of
the decode kernel list. Changing just the expansion instructions or
doubling the prefill tile height failed to give a consistent win.
We also tried 384 output columns with [packed FP4 in shared memory][packed]
and unpacking in registers. At 33,792 rows a 64 × 384 variant took
20.45 ms against 21.12 ms for the existing kernel. A second screen
put the two within the variation of the controls. We left it out.
The comparison keeps DGPP's shipped weight and activation settings.

### Long-context indexing

The [Spark-DS41F indexer][indexer] has separate plans for full histories
and candidate lists. Its long-context plan can rank blocks of 32 keys
by their maxima before an exact selection. DGPP already shards the
encoder queries. Layers 2, 8 and 14 score the full compressed history,
which can reach 524,288 entries. At that width the original 64 MiB tile
held just 32 queries, so only 32 blocks could select winners at once.

The revised scorer assigns two queries to a thread block and shares the
128-key tile across them. The load respects the greater of the two
visibility limits. Each query masks its own output and keeps the original
FP32 reduction order. A separate contiguous selection path skips candidate
address calculations during the encoder's radix passes.

Large native four-rank walks now use 512 MiB for scores. At the encoder's
maximum width the second build could select 256 queries together. Selection
is the last consumer of the scores. Putting them beside the temporary
projections lets the expert down projection reuse that storage while the
selected IDs survive. The memory plan for this 33,792-row deployment
went from 6.32 to 6.25 GiB of shared scratch per rank.

An isolated GPU test over 273 queries and 491,520 keys took 33.9 ms for
scoring and 27.8 ms for selection originally. Sharing keys and widening
the tile reduced these to 14.1 and 9.4 ms. Specializing the contiguous
selection reduced its time to 7.4 ms in a separate test.

The third build uses the indexer's block maxima idea. For unrestricted
searches with at least 65,536 keys, the scorer also stores one maximum
per 32 keys. This leaves room for 248 queries at full width. The selector
keeps the 512 groups with the best maxima and ranks at most 16,384 keys
in the final pass. Equal maxima favor the earlier group, just as equal
scores favor the earlier key. Every excluded group therefore has at least
512 individual keys ahead of its best key. Short rows and searches with
an existing candidate list keep their previous paths.

On a fresh pair of tests at 491,520 keys, scoring and selection took
13.87 and 8.99 ms before this change, 12.49 and 0.35 ms after. A byte
comparison covered 129 queries at five widths from 131 to 524,287 keys,
including masked rows, uneven visibility and a final unpaired query.
All scores, selected IDs and counts matched. On a 522,774-token GPU
trace, selection fell from 2.70 to 0.33 seconds and scoring from 5.81
to 4.92 seconds. Trace totals here and below are diagnostic kernel
times on one rank. Times on different streams can overlap.

### Long-context attention

DGPP can stage the selected keys once per chunk and attend to both the
compressed history and sliding window in a single kernel. Its 40 MiB
staging area holds 40,960 decoded keys. After about 82K prompt tokens
the history could exceed this limit. The second build then staged keys
again for each tile of 24 queries. The long trace contained 171,800
separate attention launches in addition to 136 fused launches.

The four-rank prefill path writes the attention result directly to FP8.
The third build borrows its unused BF16 output buffer until the output
projection starts on the same stream. It checks both the entry count
and the full workspace size before using this path. The same trace now
has 640 fused launches and only 80 separate ones. The change requires
no increase in the deployment's memory budget.

### Dense projections and FP8 conversion

The large attention projections can now use cuBLASLt. A packing kernel
writes both sets of scales in the [block scaling layout][lt]. It repeats
each power-of-two weight scale across the 32 rows that share it.
Splitting the reduction over K changed some BF16 results, so the path
requires an unsplit algorithm with zero library workspace. The existing
kernel handles short inputs, incompatible layouts and unsupported plans.

At 4,224 rows the 1,280 to 8,192 projection took 0.65 ms with packing,
down from 0.88 ms. The 4,096 to 1,024 and 2,048 to 5,120 projections
fell from 0.28 to 0.21 ms and 0.74 to 0.53 ms. The tests compare BF16
results for strided inputs and outputs, partial tiles and repeated use
of the workspace.

DGPP also converts pairs of floats to E4M3 with hardware saturation and
rounding to nearest even. The activation test exercises every finite
BF16 bit pattern, including groups with mixed magnitudes. On the long
trace the fused attention kernels took 6.68 seconds in total, down from
8.63 seconds with the same staging and scalar conversion. The routed
gate and up projections still took 6.84 seconds, the down projection
4.96 seconds and the ordered accumulation another 4.14 seconds.

### Decode scheduling

Spark-DS41F uses five DSpark drafts on four ranks. DGPP's template
can verify up to seven. In short development runs with 90 seconds
of measured load after 22.5 seconds of warmup, lowering the cap to
five alongside the split expert experiment changed engine decode
from 77.75 to 77.93 tokens/s at one client and from 182.98 to 200.85
at eight. The split applies only to large prefills. The five-draft
setting also turns off DGPP's seven-draft scheduling policy, so the
test cannot attribute the change to width alone.

With seven drafts, DGPP gives more verification rows to requests
with more work left. That helps the last request in a burst finish
sooner. In a continuous stream it moves capacity away from older
requests each time a slot refills. The alternative keeps progress
weighting when slots have taken the same number of passes. Otherwise
it uses estimated draft acceptance and each request's output limit.

In a second run, batches with four or more active requests could also
shorten the next DSpark block. The width is the mean number of rows
verified per request rounded up, plus one for growth, capped at seven.
A single width applies to a captured batch. The confidence buffer retains
the full stride, while draft hidden states and base logits use the active
width. A shorter noncausal draft can change proposals. Verification still
uses the full target model.

Spark-DS41F's [adaptive verifier][adaptive] lowers the cost of extra
rows in larger batches. In a DGPP eight-client trace, the medians for
18, 22 and 29 rows were 69.43, 74.66 and 82.00 ms on the scalar
conversion build. The requests and expert selections vary by step.
To test a lower marginal cost we ran the 300-second eight-client
workload with a 48 ms base and 1.36 ms per row. The template uses
31.1 ms and 1.85 ms. All 270 requests matched the reference queue.
The trial committed 17.56 tokens per step but took 86.02 ms per step,
for 204.11 engine decode tokens/s. The third campaign delivered
16.16 tokens in 79.02 ms per step. We kept the shipped values.

### Checking the L2 prefetch window

Spark-DS41F [varies the prefetch budget by operation][prefetch].
DGPP uses an 18 MiB window in this deployment. A separate 12 MiB
trial on the second binary looked promising over 90 seconds after
60 seconds of warmup. A fresh campaign at 12 MiB did not reproduce
the gain over the full five minutes.

| Engine decode tokens/s | 1 client | 8 clients |
|---|---:|---:|
| 18 MiB, first 90 measured seconds | 81.15 | 199.12 |
| 12 MiB, short trial | 82.51 | 207.99 |
| 18 MiB, full Sonar run | 80.92 | 203.00 |
| 12 MiB, full Sonar run | 80.80 | 200.86 |

The standard decode geometric means also fell by 0.3–0.7% at all four
concurrencies with the smaller window. At 1M the cold engine result
was within 0.1 seconds of the 18 MiB run. We kept 18 MiB.

## Follow-up probes

The next scorer change left the tile sizes alone. We unrolled the
fixed-length loads and checked the final unpaired query inside the
load loop. Both groups of warps still load the keys. In a fresh test
on 273 queries over 491,520 keys, scoring fell from 12.61 to 9.60 ms.
The same five widths passed the byte comparison. Asynchronous copies
and moving both queries into each warp were slower.

Each shared expert has two 576-column input projections per rank.
The weight scales now fill four complete tiles of 128 rows and half
of a fifth. Padding the final tile lets cuBLASLt handle these matrices
as well. The two projections read the packed token rows directly.
Their scale workspace reuses the activation buffer on the same stream.
For a single 33,792-row projection with a contiguous input, the
isolated time including packing fell from 1.64 to 1.28 ms. The down
projection showed little gain and keeps its previous implementation.

The follow-up repeated the third build's instrumented prompts once
each. Engine prefill at 32,761 tokens took 3.839 seconds versus 3.832.
At 522,774 tokens it took 50.863 seconds versus 51.759. These are
single observations under Nsight Systems. The larger trace showed
the same 461 scoring launches, down from 4.92 to 3.83 seconds on
rank zero. There were 640 more cuBLASLt launches, two per encoder
layer in each of 16 chunks. Both changes ran together, so the
end-to-end result cannot isolate the gain from either change.

Both prompts had zero cached tokens and reproduced the earlier input
hashes, token counts and first tokens. All nine 80-token prose probes
at one and eight clients matched the earlier trace. Seven targeted tests
passed on this build, including the new strided shared projection case.
There is no full Sonar result for this revision.

## Build records

The control executable embeds `0fc98507b655`. Only documentation and
agent guidance changed between that revision and the test checkout
`1002c83a6c315fa62405319e857022143b132b23`. We built the development
servers before committing the changes. The source and deployment files
for the three runs match commits `97da1c47`, `99925dfb` and `2fb0d650`
in order. The final follow-up matches `2016b184`. Each measured boot
used one binary on all four ranks, checked before and after with zero
process swap. The operation streams agreed across all ranks within each
boot.

| Development build | Server SHA-256 |
|---|---|
| Mapped control | `371ef2f90211923f2a883b117f9111c4fe22c7ea09a0165c29e7019222560ad5` |
| Direct reader | `6697876ce701944001d55aeac88ce98066b25b6034279d2132f6bdf7495d94ce` |
| Split expert experiment | `67b0379c4ee84d6cffbd4d833da47f30f6005a42f2854833f71ef48ead52a92d` |
| Direct reads and burst scheduling | `1ee1f3c80e1c4c6bcd6140081cc4c322272d83f5f3d06e6833ef9df4e953a53b` |
| Also paired queries and adaptive batch drafts | `67eae8292bb16c2979dbbc57d6ae1353a83e5a8f483d963c11f46f04031687cd` |
| Long-context and projection changes with scalar conversion, trace only | `dceaa37b3f428ee949c6ce2538f3686e06a12de5a69c68cac7c0a0fe31902818` |
| Third run, including paired FP8 conversion | `90931883cd07434c5e61cdac13929d3ba1af17fb5c732d037964cd44a17fc0a9` |
| Unrolled scorer and scheduling trial | `1b0e0e9081b6077bc63c9b11eb20949b037da91d9e80764334ee4c6d7e090466` |
| Unrolled scorer and shared expert projections | `245d904506303d5f8996438a74c6d529b73ad95b49e39f337d66a87463a15c00` |

For the three campaigns, the SHA-256 digests of the source
changes (`git diff -- src deploy`) relative to the checkout were
`cdc2936588a95423c6e14b459d4377d4686e4518031bad8a91d34ef463052ab4`,
`a108c99476a01098e71af5432b4f2bed847366eb2a35f44b9ddf7f5e19fef85d`
and `f28efb4245723a8d08d99e8daf43031b2ba2f4c69bfddca756c9dd5d2d40ed0b`,
respectively. The intermediate trace with scalar conversion used
`974149dcdb0824d05b7749bb34eed60f386dad40206ae3a03c607f5181f6aca8`.
The follow-up builds used
`4ff1bdcfeec5bcc89962d44a76eb58afb71b23efeaa5098dafb27e56ee1871f5`
and `cdbf3154e211deee0eeb5552c8dbc02989a8551586cecd5d654b8733c18ad7d9`,
respectively. The eight-client scheduling trial changed the two cost
estimates at launch. An incomplete replay contributed no results.
The separate 12 MiB campaign used the second binary,
with only the deployment's `l2_prefetch_window_mib` value changed.
Its source and deployment diff digest was
`b3f3a4410d50ec9f11aaf442cb198e4cad072a9d8a0b262586e3fc963d01f8e0`.

The full runs used an otherwise idle fabric, with no overlapping world,
benchmark or build. Production was already down when the work began
and remained down.

## Replaying Sonar

Use the [four-rank deployment](../../deploy/cluster_deepseek-v4.1-flash-1214_mxfp4-fp8_w4.example.json)
and [campaign prerequisites](../benchmarks.md#workload-and-timing).
The optional comparison uses [Sonar at the release revision][sonar]
and the model's tokenizer in the local Python environment. It leaves
the normal campaign phases unchanged.

```bash
git clone https://github.com/christopherowen/Sonar.git /tmp/dgpp-sonar
git -C /tmp/dgpp-sonar checkout --detach d430736ed3af6821bf131b711add441b155a8d68
python3 scripts/serve_campaign.py run \
  --config deploy/cluster_deepseek-v4.1-flash-1214_mxfp4-fp8_w4.example.json \
  --out benchmarks/results/flash-1214-sonar --phases serving,prefill,api \
  --probe-tag spark1221 --sonar-root /tmp/dgpp-sonar
python3 scripts/serve_campaign.py summarize benchmarks/results/flash-1214-sonar
```

Sonar shuffles the same prompt set with seed zero. Each concurrency
warms up for 60 seconds and runs ten 30-second windows. DGPP's generic
streaming client uses `ignore_eos` and disables thinking. The probe
checks that every request generated exactly 256 tokens and that the
scheduler accounted for every token on the idle server. It checks for
zero cached prompt tokens in place of vLLM's per-request cache salts.
At a window boundary the generic Sonar client estimates the cumulative
token count from streamed events and final usage. A scheduler scrape
at each boundary provides independent engine counters. Engine decode
excludes first tokens and uses only time in decode steps.

For prefill, repeat the five sizes in order three times. Each document
starts at a seeded file in the local Python installation. Count with
the checkpoint tokenizer and rescale the character budget once. The
first line carries a distinct seed. Compare actual input token counts
against the raw suite, since a different Python installation can change
the input. Each probe verifies one completed prefill and checks every
prompt token was computed.

[release]: https://github.com/christopherowen/spark-ds41f/blob/2c80ef365df279d6ff1df3d0dfab5a9c454562dd/manifests/baselines/2026-12-21-spark-ds41f-1221.json
[prefetch]: https://github.com/christopherowen/spark-ds41f/blob/2c80ef365df279d6ff1df3d0dfab5a9c454562dd/manifests/baselines/2026-12-21-spark-ds41f-1221.json#L77
[adaptive]: https://github.com/christopherowen/spark-ds41f/blob/2c80ef365df279d6ff1df3d0dfab5a9c454562dd/packages/spark_ds41/spark_ds41/spec_decode/adaptive_verification.py#L83-L107
[c1]: https://github.com/christopherowen/spark-ds41f/blob/2c80ef365df279d6ff1df3d0dfab5a9c454562dd/manifests/suites/2026-12-21-spark-ds41f-1221-tp4-single-stream/c1.json
[c8]: https://github.com/christopherowen/spark-ds41f/blob/2c80ef365df279d6ff1df3d0dfab5a9c454562dd/manifests/suites/2026-12-21-spark-ds41f-1221-tp4/c8.json
[cold]: https://github.com/christopherowen/spark-ds41f/blob/2c80ef365df279d6ff1df3d0dfab5a9c454562dd/manifests/suites/2026-12-21-spark-ds41f-1221-tp4/prefill.json
[switched]: https://github.com/christopherowen/spark-ds41f/blob/2c80ef365df279d6ff1df3d0dfab5a9c454562dd/experiments/2026-12-18-tilelang-prefill/README.md#L236-L241
[sonar]: https://github.com/christopherowen/Sonar/tree/d430736ed3af6821bf131b711add441b155a8d68
[dgpp-hf]: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522
[spark-hf]: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe
[indexer]: https://github.com/christopherowen/spark-ds41f/blob/2c80ef365df279d6ff1df3d0dfab5a9c454562dd/packages/spark_ds41/spark_ds41/tilelang/indexer.py#L5132-L5184
[reader]: https://github.com/christopherowen/spark-ds41f/blob/2c80ef365df279d6ff1df3d0dfab5a9c454562dd/packages/spark_ds41/spark_ds41/direct_io/_batch.c
[ticket]: https://github.com/christopherowen/spark-ds41f/blob/2c80ef365df279d6ff1df3d0dfab5a9c454562dd/packages/spark_ds41/spark_ds41/tilelang/moe.py#L3951-L3991
[packed]: https://github.com/christopherowen/spark-ds41f/blob/2c80ef365df279d6ff1df3d0dfab5a9c454562dd/experiments/2026-12-18-tilelang-prefill/tilelang/0014-sm120-packed-fp4-smem-mxf8f6f4.patch
[lt]: https://docs.nvidia.com/cuda/cublas/index.html#d-block-scaling-factors-layout
