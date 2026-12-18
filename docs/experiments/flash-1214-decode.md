# DeepSeek V4.1 Flash 1214 decode on four GB10s

We profiled the eight-slot 1214 template with two switched RoCE rails
and local NVMe for Engram tables on 2026-12-16. The controls used
`ebb753abb3e1a4d9385ee52967fb01d7e4d9aab6`, binary SHA-256
`47782cfa15be32cafdc18056de413e73bd72259f4d80c0be606ec32b2c291813`.
The controls and candidate ran separately on the same four hosts.
Every rank ran the expected binary, showed zero process swap before
and after each test and agreed on the operation stream. These are
development measurements. The [benchmark campaign](../benchmarks.md#workload-and-timing)
has its own workload and timing rules.

## Separating compute from waits

* In a graph replay with four ranks, splitting the destination's quarter across
  both rails and gathering the folded BF16 quarters cut a 43-row
  reduction from 82.2 to 74.4 µs and a 64-row reduction from 114.7 to
  94.4 µs. With a rotating 12 µs rank delay the corresponding times were
  93.6 to 86.7 and 126.2 to 106.5 µs. Each result uses the median of the
  slowest rank per repetition. Every output matched a rank-ordered FP32
  fold rounded once to BF16.
* For grouped listed attention, writing softmax statistics, probabilities
  and indices in place of full FP32 value partials shrank the intermediate
  from 32 KiB to 704 bytes per split. At 23 rows and 88 listed keys the
  isolated attention time fell from 126.4 to 30.8 µs. Scoring up to four
  short splits with one set of query loads took 22.6 µs. Both CUDA kernels
  must wait on their graph dependency. Standalone tests missed a race
  found by comparing the two paths in a live graph. After the fix, the
  maxima, sums and value partials matched on all ranks for both cache
  formats.
* Nsight Compute attributed 17.4 million shared-memory bank conflicts
  to one 21-row gate and up projection. Adjacent lanes read vectors
  32 BF16 elements apart. Permuting the vector locations in shared
  memory removed the conflict warning. We also changed the five
  weight chunks per lane from groups of four and one to groups of
  three and two. Each lane accumulates the same products in order.
* One apparent collective stall came from storage. On three hosts, a
  timed 4 KiB direct read after 95 ms idle took 1.1–1.5 ms median. After
  105 ms idle it took 10.1–10.3 ms. At 28–42 rows, host timing showed
  9.5–9.8 ms in the first Engram gather on those hosts against 3.1 ms
  on rank zero. Rank zero then spent the difference inside the reduction.
  The later Engram layer had no such stall.
* To reproduce the wider passes we set `mtp_schedule_row_ms` to 1.65
  and `mtp_schedule_sampled_scale` to 1.0 for a 240-token coding trace.
  Requesting the pending tokens' pages during the previous draft and
  limiting read hints to intersecting pages reduced the first Engram
  reduction from 7.55 to 0.30 ms at 33 rows and 7.57 to 0.32 ms at 38.
  Across the 33-, 38- and 43-row graphs, waits over 4 ms fell from 55 of
  55 to 1 of 54. The normal gather still reads every live row. This
  changes neither the cache location nor the file layout.

## Output and timing checks

The optimized build used the same base revision and had SHA-256
`075fe8352d25d3fbc56174cc0e74b4740fe5aed1aa5178c75d90de9e1f2ef370`.
The trace before adding early reads used
`54c9bdddb8ec25b4b8b30b6f1dc75b77bbc1358a36fff029382e6feb628896fa`.
It already included compact attention, the expert gate changes and
two-stage reductions. The later trace also included split packing.

We used `scripts/timed_load.py` with 160 output tokens, greedy decoding,
two repetitions of each class and the regular schedule. The table gives
median **engine decode tokens/s**. The two control boots used the same
baseline executable. All 52 prompt hashes, responses, lengths and finish
reasons agreed across the three runs.

| Clients | Class | Control 1 | Control 2 | Optimized |
|---:|---|---:|---:|---:|
| 1 | Code | 102.01 | 102.48 | 103.50 |
| 1 | Prose | 62.11 | 62.52 | 62.85 |
| 4 | Code | 163.09 | 163.19 | 169.56 |
| 4 | Prose | 124.48 | 124.32 | 126.80 |
| 8 | Code | 191.13 | 190.25 | 209.22 |
| 8 | Prose | 163.08 | 163.04 | 169.61 |

One ablation removed the GPU's L2 prefetch. It cost throughput at every
tested concurrency. A different trial put the shared expert on the
tensor-core path. It changed 50 of 52 greedy replies and produced no
clear gain at eight clients. The optimized build keeps the existing
shared-expert arithmetic and L2 prefetch.

## More drafts and wider verification

We tested two changes separately on the optimized implementation.
One prototype extended the physical DSpark block and proposal capacity
from five to seven. The other kept five positions and used
`mtp_schedule_row_ms=3.35` and `mtp_schedule_sampled_scale=1` to make
additional proposals cheaper in the scheduler's estimate.

For coding we used Astrolabe Standard prompt bodies with local case
IDs, thinking off, temperature and top-p 1. Each request had
a 2,025-token budget at one client and 777 at four and eight.
The rates estimate streamed tokens/s between the last first token and
the first completion, weighted by tokens per update. Each cell averages
two bursts with matching seeds and prompts. Round counters exclude a
further 350 ms at each end of that interval.

| Coding, estimated streamed tokens/s | 1 client | 4 clients | 8 clients |
|---|---:|---:|---:|
| Control | 101.8 | 172.2 | 192.5 |
| Optimized | 99.9 | 173.8 | 218.2 |
| Optimized, separate boot | 99.2 | 177.0 | 209.9 |

On the separate boot we also checked that the host swap-out counters
stayed flat during timing on every node. At eight clients, rounds
averaged 91.72 ms and 19.21 tokens, compared with 97.02 ms and 21.19
tokens in the first optimized run. The shorter rounds did less work.
At one client, both optimized runs committed 3.57 tokens per round
against the control's 3.74. Sampled output can differ between runs
as the batch and verification schedule change.

We used the first optimized boot for the regular schedule below.

| Policy | 1 client | 4 clients | 8 clients | Rows per round at 8 | Tokens per round at 8 | Round ms at 8 |
|---|---:|---:|---:|---:|---:|---:|
| Five positions, regular schedule | 99.9 | 173.8 | 218.2 | 22.14 | 21.19 | 97.02 |
| Seven positions, regular schedule | 91.9 | 175.6 | 208.3 | 20.52 | 19.93 | 95.58 |
| Five positions, lower row cost | 96.1 | 180.1 | 220.5 | 26.77 | 24.06 | 108.65 |

At eight clients, only the lower cost estimate increased the number of
rows selected. Longer rounds offset most of the gain in tokens per
round. Both changes slowed the single-client sample. We left the
template unchanged.

## Sharing gate and up weights across more tokens

We grouped up to eight routed slots per expert on the GPU. A BF16
tensor-core kernel expanded MXFP4 weights in registers and split the
5,120-element dot across four warps. We kept the paired down projection.
On one GB10 the following timings include building the new group list
from sorted pairs, the gate and up projections, SwiGLU and down. They
use synthetic routes derived from observed expert frequencies, with
six groups of 12 launches per measurement and alternating order.

| Rows | Paired µs | Grouped µs | Change in time |
|---:|---:|---:|---:|
| 21 | 1,316.7 | 1,272.4 | −3.4% |
| 26 | 1,448.9 | 1,405.1 | −3.0% |
| 31 | 1,351.7 | 1,223.8 | −9.5% |

We then ran the grouped path from 18 rows upward on four nodes.
At eight clients greedy engine decode changed from 209.2 to 204.7
tokens/s for code and from 169.6 to 170.1 for prose. Sampled coding
overlap fell from 218.2 to 212.9 tokens/s. It committed 20.21 instead
of 21.19 tokens per round. Of 52 greedy requests, 36 produced different
text. The change in arithmetic makes the runs follow different tokens
and routes. An isolated projection speedup alone cannot predict
performance on those paths.

### Checking numerical error independently of text

To compare different sums on the same inputs, we ran the paired and
experimental kernels side by side in two diagnostic builds. Only the
paired output fed the next layer. Each rank used its actual token
activations, expert IDs, MXFP4 weights and scales. We decoded the
weights separately and accumulated dot products in FP64 for about one
in 128 output positions. We also checked every position where the
kernels produced different BF16 SwiGLU outputs. For that comparison
we converted the FP64 dot to FP32 and applied the usual clipping,
nonlinearity and BF16 rounding points.

We ran code and prose at eight clients with a 96-token limit and the
lower row cost. The table uses the first 2,400 eligible layer calls
per rank. Relative L2 error is measured on the sampled gate and up
dots before BF16 rounding, averaged over ranks. The peak is the worst
sampled absolute error across ranks. The last column counts disagreements
with the reference on positions where any variant in the run differed.
Compare that column within each run. Positions where all variants
agree contribute the same error to all of them.

| Run | Accumulation | Relative L2 | Peak absolute | BF16 disagreements |
|---|---|---:|---:|---:|
| 1 | Paired | 4.46e−8 | 5.13e−6 | 49,234 |
| 1 | Grouped, one chain | 6.79e−8 | 1.52e−5 | 70,007 |
| 1 | Grouped, eight chains | 4.71e−8 | 7.57e−6 | 49,926 |
| 2 | Paired | 4.47e−8 | 7.21e−6 | 43,999 |
| 2 | Independent MMA results, two FP32 sums | 4.71e−8 | 7.21e−6 | 45,341 |
| 2 | Independent MMA results, four FP32 sums and FP64 final fold | 3.70e−8 | 3.78e−6 | 32,105 |

The second run covered 888,606,720 SwiGLU outputs and 6,914,240
sampled gate and up pairs. The last variant improved the dot error on
every rank. The relative L2 error of the final BF16 activations
against unrounded FP64 SwiGLU was about 0.00294 for both implementations.
These are local numerical checks. They do not establish equal accuracy
for the entire model.

### Dependence on batch width

We timed the more accurate grouped variant twice without the diagnostic
kernels. The first build switched from paired to grouped at 18 rows.
The second used grouped arithmetic at every decode width, including
one token. Both used the regular schedule. The numbers below are
median **engine decode tokens/s** for the same greedy probes.

| Clients | Class | Paired | Switch at 18 rows | Always grouped |
|---:|---|---:|---:|---:|
| 1 | Code | 103.50 | 104.33 | 104.74 |
| 1 | Prose | 62.85 | 63.00 | 64.93 |
| 4 | Code | 169.56 | 167.53 | 165.88 |
| 4 | Prose | 126.80 | 128.56 | 132.03 |
| 8 | Code | 209.22 | 213.94 | 209.81 |
| 8 | Prose | 169.61 | 173.69 | 172.29 |

The 52 requests covered 16 distinct prompts. With the switch, 13
prompts yielded different replies on repeats at the same concurrency.
The live batch can grow and shrink during a request. In both builds
that kept one arithmetic path at every width, each prompt produced a
consistent reply, including all eight prompts tested at more than one
concurrency. The two builds could still produce different replies
from each other.

We retained the paired path. At eight clients the always-grouped
kernel shortened code rounds from 94.8 to 91.5 ms, but mean commits
also fell from 19.87 to 19.22 per round. At one client its better
code throughput came from more commits despite a slightly longer
round. On the longer sampled coding workload, eight-client streaming
overlap averaged 218.2 tokens/s for paired and 215.9 for always grouped.
The paired CUDA test now compares the live prefix at 4, 13, 23 and 43
rows, including padded batches, and checks the output bounds.

### Remaining cost

In the wider coding trace, seven passes with 23 target rows and 40
draft rows averaged 92.3 ms. The 40 target layers spent 38.0 ms in
routed gate and up projections and 20.0 ms in down projections. Three
draft layers added 2.9 ms of routed projection work. All-reduces took
7.7 ms including waits. Some kernels overlap on separate streams.
These times describe where to investigate and cannot be added to
estimate end-to-end savings.

## Grouping both projections

We also tested sharing the down projection across up to eight routed
rows. A separate check used the same BF16 activations and MXFP4
weights for the grouped and paired kernels and recomputed one dot in
64 in FP64. The sample covered 142,348,800 outputs per rank. Relative
L2 error fell on all four ranks, from 1.10–1.28e−7 to 6.07–6.34e−8.
The largest absolute error across ranks fell from 1.82e−4 to 6.24e−5.
Thirty repeated greedy requests agreed with the first run of each
prompt at the same concurrency. We excluded this instrumented build
from timing.

To measure reuse, eight clients copied distinct pieces of source text
for 320 tokens each, with seven draft positions and adaptive verification
off. Both builds returned identical text on all eight requests.
We compared the first 27 full 64-row graph replays on rank zero. Median
step time fell from 175.91 to 147.44 ms. Gate and up time fell from
73.63 to 50.50 ms and down time from 39.63 to 32.48 ms across the 40
target layers. These medians are separate. This deliberately wide
workload favors reuse. Smaller batches and less predictable text need
separate checks before adopting this policy.

## Prefill profiles

The native prefill router now forms independent BF16 tensor-core dot
products, adds the partials in FP32 and finishes in FP64. In a diagnostic
build we compared 1,015,808 scores per rank with a direct FP64 calculation.
All four ranks route the same inputs. The root mean squared error of
the scores fell from 1.51e−8 to 1.16e−8 and the largest absolute error
fell from 1.17e−6 to 3.47e−7. Small numerical changes can still alter
the selected experts and the generated text.

For a cold 33,466-token prompt, we profiled the same seven-position
configuration before and after changing the router, vectorizing the
six-expert accumulation and pipelining the staged attention reads.
Time to first token fell from 9.756 to 9.124 seconds. Rank zero spent
613 and 182 ms respectively in the main router dot kernels, 339 and
260 ms combining the expert outputs, and 1,121 and 912 ms computing
attention partials. Some of the savings overlap communication. Neither
this probe nor the fixed-width decode trace is a campaign measurement.

The diagnostic builds use the same base revision as above. The binary
SHA-256 values identify the exact executables used for each check.

| Check | SHA-256 |
|---|---|
| Down accuracy | `248883c931c7d87863e82a4229230e150ee2599ff21bb4eac14d9715a5248fdc` |
| Router accuracy | `f66cba0c80395f3b72cfe25dea2fa0321bf1f78f5c950610573bffb72e0ec3b4` |
| Paired decode | `e4cea1fdda302f666ecb6377d0041597c2ded82dc0d4a13fd96998d542819dd9` |
| Prefill control | `8f048ed17d9234a61a8babbf97b08f1be1fcdece32ce89aab362097c11899b03` |
| Grouped decode and pipelined prefill | `5a4c50b692f6c6a6e80db68a2760bcc5ffc1fca07d97c988d6a61686cedbdc93` |

## Timing the second Engram gather

The seven-position, 64-row copy test still showed occasional stalls
at the first Engram reduction. The host previously read both tables
at the start of verification. We kept the hash there and scheduled
the second gather two layers before its consumer at layer 14. This
shortens the gap before the next draft's read hints. The same rows
come from the same files, with no extra I/O requests.

In the first 27 full passes, waits over 4 ms fell from 14 to 4.
Median time in the first Engram reduction fell from 7.02 to 0.54 ms
and median graph duration from 147.44 to 136.48 ms. The coding trace
showed little change, from 157.33 to 157.03 ms. All eight copy and
eight coding replies matched between builds. The staggered prototype
used SHA-256
`f9679081e33deb579c415d1bbfa3e3564b3a261ffb8d4b8ab0045f60e94d90ad`.
The regular path keeps a single gather through 43 rows, where the
earlier draft hints already avoided almost all the waits.

## Cold prefill checks

We ran three distinct prompts per length in the same order on separate
boots, with one request at a time, a one-token output and the regular
five-position schedule. The table shows **median engine prefill seconds**.
Every prompt had zero cached tokens. All four ranks agreed on the binary
and the operation stream. Process swap was zero and host swap-out
counters stayed flat throughout timing. These are unprofiled probes
on the base revision above, separate from the campaign.

| Approximate prompt tokens | Shared attention staging | With asynchronous scale loads | With register-only attention finish |
|---:|---:|---:|---:|
| 512 | 0.340 | 0.331 | 0.332 |
| 2,048 | 0.816 | 0.798 | 0.796 |
| 8,192 | 2.240 | 2.182 | 2.176 |
| 32,768 | 8.543 | 8.350 | 8.318 |

The expert kernels copy E8M0 scale pairs alongside the packed weights.
The gate and up projections use four pipeline stages and the shorter
down projection uses three. The attention finish keeps each pair of
rotated dimensions together in a lane. With 128 rows, 16 heads and
four main splits plus the window, this cut the isolated finish from
33 to 23 µs. A bitwise test includes empty splits, padding and the
signed zeros produced by rotating an empty live row.

| Build | SHA-256 |
|---|---|
| Shared staging | `951754ac104fcc71bb18d75eb77a31f0683a8954d34648ba145ef411f54492c3` |
| Scale loads | `95eb79144c1629e3f1bf4fc66c8581c9fd010a8afac17913e288f18b4a5bfede` |
| Attention finish | `365a226883b7c4145c3c6b51fb3a30732a1d4437e93cc17dce51527736687103` |

## Draft expert reuse and routing

In separate builds of the seven-position prototype we changed just the
draft projections, then just the target router. We used the same
staggered gather and grouped target projections in all three builds.
Each test sent eight concurrent requests with 320 output tokens.

| Median time in the first 27 full copy passes, ms | Staggered control | Paired draft | Tensor-core router |
|---|---:|---:|---:|
| Draft gate, up and down projections | 4.77 | 3.64 | — |
| Routing across all layers | 2.85 | — | 1.26 |
| Whole graph | 136.48 | 136.45 | 138.34 |

The paired draft reuses the target's MXFP4 tile with a stride of four
slots per token. Both projections matched the slot kernels bit for bit,
including when the number of live rows changed. The 16 copy and coding
replies also matched. With 64 possible experts the isolated pair of
kernels took 1.42 ms at 56 draft rows against 1.69 ms for the slot
kernels. At ten rows they took 533 µs against 520 µs. We kept the
ordinary slot path below 20 rows. Communication took another 0.69 ms
in the paired copy test, so the projection saving did not translate
to a clear graph speedup.

The router trial used the prefill dot product in decode. The coding
replies changed and the whole graph took longer on the identical copy
replies. We kept the original decode router.

| Prototype | SHA-256 |
|---|---|
| Paired draft | `2760f6d7d58314948444c8ba9fad315f6bf38b98ba82dbee1a40102e9b048534` |
| Tensor-core router | `1d52a3504d7c274bedccafc6a83cbdcf286639b09db6f7a78d8dcf3c955f7fd7` |

## Dense prefill and index selection

The E4M3 projections now stage one FP32 scale pair per 32 columns
and fetch the activation scales and matrix bytes asynchronously.
On 8,192 rows, the 5,120-to-1,280 projection took 1.04 ms against
1.69 ms for the previous loop. Across the eight FP8 shapes in the
CUDA test the worst errors against FP64 were unchanged. Applying the
same loading strategy to the routed four-bit weights hurt throughput,
so those weights keep their separate pipeline.

The prefill selector forms the same composite key as decode directly
from the score and entry ID. Radix selection narrows the contenders
before sorting the winners in entry order. When every visible entry
fits, the selector can return the list without ranking it. For 1,024
queries and about 4,096 entries per query, selecting 512 entries took
195 µs in isolation against 1,217 µs with a streaming sort. The tests
include ties across the cutoff, partial final blocks, restricted pools
and a 2,048-entry selection budget.

We repeated the cold probes above with the ordinary five-position
schedule. These medians are **engine prefill seconds**. Each boot
served three probes per length, all with zero cached tokens. The
binary hash matched on all four ranks, the operation streams agreed
and the server processes had zero swap. The host swap-out counter
on rank zero increased by 32 pages on the first boot and 18 on the
second. That limits what we can infer about small differences.

| Approximate prompt tokens | FP8 pipeline and draft pairing | With radix selection |
|---:|---:|---:|
| 512 | 0.321 | 0.319 |
| 2,048 | 0.773 | 0.767 |
| 8,192 | 2.092 | 2.075 |
| 32,768 | 7.976 | 7.811 |

| Build | SHA-256 |
|---|---|
| FP8 pipeline and draft pairing | `a86ad233017dbe55625d633e79ff3016b631c092e6904f0fa4b3df68f651c09b` |
| With radix selection | `afc3694ccd6c7af0fa1e5377f51fa08fa617e4c6d6dcec8bca4b6311039a23df` |

## Streaming expert loads and paired projections

We replayed five prompt classes with greedy sampling and a 256-token
output budget. Each entry is the mean of the five engine decode rates.
We used the same 75 inputs and seeds in each run. All prompts had zero
cached tokens. The four ranks agreed on the binary and operation
stream and every serving process had zero swap. The control host on
rank zero paged out 2,223 pages during the run. The host counters
were flat in the two trials. Treat small differences as provisional.

| Clients | Earlier FP8 pipeline | Streaming loads and paired projections | Grouped tensor-core experts and paired projections |
|---:|---:|---:|---:|
| 1 | 92.4 | 92.6 | 90.7 |
| 2 | 131.8 | 133.8 | 134.0 |
| 4 | 160.8 | 162.4 | 164.8 |
| 8 | 206.8 | 209.8 | 213.5 |

The streaming variant used the paired expert kernel from two target
rows and streaming weight loads through 32 rows. It reproduced all
75 control replies. On 17–32 rows the two dense projections also
shared the activations between two tensor-core tiles in registers.
The grouped expert variant used a different dot-product reduction.
Only 13 of 75 replies matched the control. Its timings include the
changes in tokens, acceptance and expert routes.

| Diagnostic build | SHA-256 |
|---|---|
| Earlier FP8 pipeline | `a86ad233017dbe55625d633e79ff3016b631c092e6904f0fa4b3df68f651c09b` |
| Streaming loads and paired projections | `20d6ba3be9b98b26b258d46ca9a9bb5ac3bb9b4d0cefd4a6b4b93d8f7f201f14` |
| Grouped experts and paired projections | `4e99ac185300e5d5825056b0c5a2939867f4dab3807c54029ba16b32f45b9ca6` |

## Fusing the attention update with the FFN input

The native prefill path projects the four updated streams while
they are still in shared memory. It also computes the next input from
the BF16 values it writes. The projection keeps 64-product partials
and combines the four streams in a balanced tree. We measured 479,040
projection values per rank against FP64 on the loaded checkpoint in
an instrumented build. RMS error fell from 5.108e-5 to 1.997e-5.
Peak absolute error fell from 8.673e-4 to 3.435e-4.

A separate test caught a rounding difference in the collapse. The
original kernel rounds the second product before folding in the first
with a fused multiply-add. The updated path now spells out that order.
The CUDA test checks the streams and collapsed inputs bitwise and
compares the coefficients against a double-precision calculation.
Mixed batches keep their decoder rows on the ordinary decode path.

## Parallel compressor and index projections

The BF16 projection loop used to launch one group of at most 128 rows
at a time. On 2,048 rows that serialized 16 launches of eight blocks
for the compressor and one block for the index weights. We now put all
the tiles on a single grid. The new tiles keep the original order of
the 64-column groups and the products within each group. Both FP32
and BF16 outputs matched the narrow kernel, including ragged input
and padded row strides.

The table reports median engine prefill seconds across three cold
probes at each length with the usual 4,096-token idle budget. Every
probe used the same input as its counterpart, hit zero cached tokens
and requested one output token. All four binary hashes matched the
expected build on each boot. Both runs had identical operation streams
across ranks, zero process swap and no increase in host swap-out counts.

| Approximate prompt tokens | Fused update | Plus parallel projections |
|---:|---:|---:|
| 512 | 0.318 | 0.312 |
| 2,048 | 0.758 | 0.751 |
| 8,192 | 2.060 | 2.007 |
| 32,768 | 7.604 | 7.280 |

| Build | SHA-256 |
|---|---|
| Fused update | `e9c375a670a329b4266e3e7a794dfcbc6cb641fdeb1c16ca6d265fa53aad4c98` |
| Parallel projections | `0bc917bf63987e7e1030b0a71b55c015f275af4bb02acbeeea7cf13afaefebc1` |

## Native prefill projections and residual traffic

The DSpark expert chain only sees the draft block. Sizing its workspace
to the maximum decode rows saved 0.60 GiB per rank in the memory plan
for 4,096 prompt rows. Larger dense FP8 projections now reuse the same
weight fragments across 128 rows. On the 4,096-row output projection
with K = 2,048 and N = 5,120, the isolated time dropped from 0.89 to
0.77 ms. The larger tile matched the grouped kernel bit for bit. The
64-row path remains in use for K below 1,024 and for small grids.

A separate probe with the same binary raised the idle prefill budget
and floor to 16,384 tokens and reduced the prefix cache from 14 to
4 GiB to fit. Its 32K median was 7.239 s, within 0.011 s of the
4,096-row run. We kept the existing budget and cache size.

We also tested deferring the feed-forward residual update until the
next attention site. When the sites are adjacent, each row block
projects its new residuals as it writes them. An intervening Engram
gate or DSpark tap still sees the updated streams. The separate
projection and fused projection now use the same per-stream sums and
produce identical collapse and coefficient bits in the CUDA test.

These development probes used three cold prompts per length with
matching token counts, one output token and no cached tokens. The
table gives median engine prefill seconds. Both trials used the usual
4,096-token idle budget. Each deployment passed the binary and
operation-stream checks on all four ranks with zero process swap
and no new host swap-out pages.

| Approximate prompt tokens | Larger dense tiles and bounded draft workspace | Plus deferred residual update |
|---:|---:|---:|
| 512 | 0.317 | 0.314 |
| 2,048 | 0.742 | 0.733 |
| 8,192 | 1.950 | 1.902 |
| 32,768 | 7.228 | 7.051 |

| Diagnostic build | SHA-256 |
|---|---|
| Dense tiles and draft workspace | `decbe1f3d0bd8b90a51678931707b0268995affa514eb729a362a621dd219821` |
| Deferred update prototype | `f381434ec39d7254bb2cf879b66488a7e723a84c3fa6ea086ad12e2b1a67fd34` |

## Separating scheduling from arithmetic

A repeat with the integrated prefill changes and a verification cost of
2.75 ms per row took 0.316, 0.727, 1.913 and 7.077 s in median engine
prefill time at the same four lengths. Two boots with that binary
(`5c750ca6209f4ec4f51c333f303dd4ddac00752d08722d30b929a18a003db9c6`)
then let us compare verification costs over the five greedy classes.
All 75 replies matched between these settings. Only nine matched the
earlier streaming-load build that preceded the prefill arithmetic
changes. Timings from across that change include differences in
generated tokens, speculative acceptance and expert routes.

| Clients | 5.20 ms per row, engine decode tok/s | 2.75 ms per row, engine decode tok/s |
|---:|---:|---:|
| 1 | 93.5 | 92.8 |
| 2 | 130.9 | 132.6 |
| 4 | 166.0 | 166.6 |
| 8 | 207.7 | 207.4 |

These are arithmetic means over the same five classes with a 256-token
budget per request. At eight clients the lower cost estimate raised
mean tokens emitted per step from 18.23 to 19.78. Average step time
also rose, from 85.8 to 93.6 ms. We kept the original scheduler setting.
Both boots passed the hash, operation stream and swap checks.

## Splitting the decode projection

At 64 rows, a native 16-row projection fills just four blocks before
splitting K. We used 80 blocks per tile, each responsible for 256
columns across all 24 coefficients. Each warp uses fresh BF16 tensor
core products of length 16, with FP32 sums within a block. A second
kernel adds the slices in FP64, applies the input normalization and
runs the single-round BF16 collapse and normalization. The scratch
fits the existing unused collapse buffer.

| Rows | Grouped projections, µs | Split projections, µs |
|---:|---:|---:|
| 2 | 8.2 | 10.2 |
| 8 | 10.3 | 10.2 |
| 16 | 16.4 | 10.4 |
| 24 | 18.5 | 12.3 |
| 32 | 24.7 | 12.3 |
| 64 | 40.9 | 16.4 |

An instrumented build
(`7248b47c6fdc959f1500faee55ecb12154a8f33397ce8bbde822e774cbdd2225`)
checked both methods against a direct FP64 calculation on identical
live activations. Each rank recorded the same 999,072 scores. RMS error
fell from 6.915e−6 to 4.273e−6 and maximum absolute error fell from
1.751e−4 to 1.306e−4. Thirty repeated greedy requests matched the
first run at their respective concurrencies. We excluded this build
from throughput comparisons.

With instrumentation removed, the split build
(`597b838ca0679498f03fe3bc7d524e8f19352b327ad27f7d9f0ae65cd829c5fd`)
ran the same 75 requests at 5.20 ms per verification row. It averaged
90.8, 133.0, 164.8 and 211.2 engine decode tokens/s at 1, 2, 4 and 8
clients. All ranks passed the hash, swap and operation stream checks.
Only 12 replies matched the previous build. In particular, the single
coding request averaged 35.0 ms per step against 35.1 ms previously,
and the single JSON request averaged 38.9 ms against 38.8 ms. The latter
emitted 4.7 tokens per step against 5.0, accounting for most of the
change from 128.9 to 121.5 tokens/s on that request. This comparison
does not establish a speedup across the workload.

## Forward capacity and row ownership

The constructor could allocate a forward workspace of 16,384 rows
while the session cursor still stopped at every 4,096-token boundary.
That left expert reuse unchanged when raising the idle budget alone.
With the session and prefix cache using the same larger cut, the 32K
probes ran two full 16,384-row walks each, then their prompt tails.

We also split the four residual streams by token. The owner of each
row receives the reduced attention or FFN output and computes its
next update and projection. An all-gather supplies every rank with
the normalized hidden rows. Each rank still runs its tensor-parallel
projections. The two halves share an expert pass. At the bounded
decoder boundary we exchanged only the retained window's residual
streams and pre coefficients in addition to the published hidden rows.

We compared four separate boots at the same base revision, with three
distinct cold prompts per length. The first two requested one token and
the third up to 96. All six replies matched across all four boots. The
two continuations ended at 68 and 96 tokens. Each rank ran the expected
binary, with matching operation streams, zero process swap and no new
swap-out pages. These are medians in seconds of **engine prefill**,
excluding generation. The larger prototypes used a 4 GiB prefix arena
to make room for the workspace, compared with 14 GiB in the control.

| Prototype | Approx. 8K | Approx. 32K | Binary SHA-256 |
|---|---:|---:|---|
| 4,096 rows | 1.933 | 7.249 | `597b838ca0679498f03fe3bc7d524e8f19352b327ad27f7d9f0ae65cd829c5fd` |
| 4,096 rows, sharded | 1.815 | 7.097 | `25e5d686c92533006ae924dfa19cd5e09a476f739b0682a9b0475a2dd2e89e9a` |
| 16,384 rows | 1.810 | 6.195 | `74ef046ed2fd3f93c70c7d1e4f9b68af71327b9e0efd6ca85572875bfa290228` |
| 16,384 rows, sharded | 1.674 | 5.804 | `f63c1be88b7cddc13ddffde30bd29405e1a9b6f0df4fb5749f6196aa676bb49c` |

## Packing the expert inputs

The owner computes the expert routes and quantizes its normalized
hidden rows with the existing activation recipe. The all-gather carries
5,376 bytes per token, including the six expert IDs and their FP32 weights.
The previous exchange carried 10,240 bytes and each rank repeated the
router and quantization. Both exchanges use the original reduce-scatter's
row boundaries.

We ran two four-rank diagnostics from base
`ebb753abb3e1a4d9385ee52967fb01d7e4d9aab6` with a 16,384-token
idle budget, a 6 GiB prefix arena and the five-position schedule.
Both used the revised staged attention layout. All 68 replies,
lengths and finish reasons matched. The operation streams agreed,
all ranks had zero swap and the host swap-out counters stayed flat.
Each probe had zero cached tokens.

The first table reports median **engine prefill seconds** over
three distinct prompts per length at one client. Two requests had
a one-token budget and the third had a 96-token budget.

| Approximate tokens | Hidden rows | Packed expert inputs |
|---:|---:|---:|
| 512 | 0.314 | 0.315 |
| 2,048 | 0.721 | 0.717 |
| 8,192 | 1.673 | 1.618 |
| 32,768 | 5.726 | 5.505 |

For the first 32K prompt set at each concurrency we also measured the
**last time to first token in the burst**, in seconds. These single
observations include queueing and client overhead.

| Clients | Hidden rows | Packed expert inputs |
|---:|---:|---:|
| 1 | 5.769 | 5.541 |
| 2 | 11.289 | 11.207 |
| 4 | 22.698 | 21.975 |
| 8 | 45.111 | 43.417 |

| Diagnostic build | SHA-256 |
|---|---|
| Hidden rows | `68c2e48b20a66b6dffd0a1e6da0fd403025cd7485432798a6eddca534ad7e82c` |
| Packed expert inputs | `102168cd102a11cf0c58055232501e90e34d57e93213ab1a5ed5d557d8faf4a4` |

## Sharing the input projections of attention

At the attention boundary the owner can also do the replicated work
before the all-gather. Each row carries the normalized query's codes
and scales, the unrotated normalized KV, and any index weights and
compressor projections the layer consumes. This takes 2,368 to 6,528
bytes. The receivers apply rotations after splitting a block back
into spans, so none of the owner's ranges needs to start at a
particular position or stay inside a single request.

The CUDA test split inputs into two out-of-order projections. Each of
six layers matched the original Q, KV, attention and output buffers
bit for bit over two consecutive chunks. A four-rank run used the
same settings, base revision and 68 cold requests as the packed
expert run, with binary SHA-256
`fc6f38a815c4387775773e7584ece1a8be680c4ed87147a9ce9541e84fcb572b`.
The ranks agreed on the binary and operation streams. Process swap,
new swap-out pages and cached tokens were all zero. All replies,
lengths and finish reasons matched, including both longer continuations.

| Approximate tokens | Previous engine prefill, s | Shared projections, s |
|---:|---:|---:|
| 512 | 0.315 | 0.319 |
| 2,048 | 0.717 | 0.723 |
| 8,192 | 1.618 | 1.565 |
| 32,768 | 5.505 | 5.271 |

Each time above is the median of three single-client probes. The
following are separate client observations of the last time to first
token among simultaneous cold requests. Each request was limited
to one output token.

| Clients | 8K previous, s | 8K shared, s | 32K previous, s | 32K shared, s |
|---:|---:|---:|---:|---:|
| 1 | 1.731 | 1.685 | 5.541 | 5.334 |
| 2 | 3.049 | 2.869 | 11.207 | 10.453 |
| 4 | 5.878 | 5.667 | 21.975 | 20.951 |
| 8 | 11.498 | 11.053 | 43.417 | 41.835 |

## Verification depth after sharing the prefill work

Each build ran the same 75 greedy requests across five classes with
a budget of 256 output tokens per request. These are arithmetic means
of the five engine decode rates in tokens/s. All builds used a
16,384-token idle prefill budget. The first two used a 6 GiB prefix
cache and the packed expert build's prefill path. The seven-position
trial used 5 GiB and the shared attention projections above.

| Clients | Paired, five drafts | Grouped, five drafts | Grouped, seven drafts |
|---:|---:|---:|---:|
| 1 | 92.0 | 90.1 | 94.6 |
| 2 | 134.3 | 131.2 | 135.3 |
| 4 | 165.6 | 165.2 | 160.8 |
| 8 | 210.9 | 216.8 | 219.5 |

The grouped kernels computed fresh BF16 tensor core dots, summed
the fragments in four FP32 chains and combined the partials in FP64.
They ran at every target width. Only 16 of 75 replies matched the
paired build. All 75 replies matched between the grouped trials.
The five-position schedule used 5.20 ms per verification row and the
seven-position schedule used 1.30 ms. The latter improved the
eight-client mean while losing ground at four clients.

In a separate instrumented run, we collected confidence and acceptance
for each offered prefix. The first position had predicted and observed
acceptance rates of 78.1% and 78.7% across 5,665 offers. At position
seven the corresponding rates were 75.9% and 58.3% across 566 offers.
The sample includes requests near their output limit. These observations
apply to the prefixes that the scheduler selected. We excluded this
instrumented build from the timing comparison.

| Build | Binary SHA-256 |
|---|---|
| Paired, five drafts | `102168cd102a11cf0c58055232501e90e34d57e93213ab1a5ed5d557d8faf4a4` |
| Grouped, five drafts | `bb5a8f11eabd80b1a2fd60b525cf1f2e5c3ebee971b184a57fd968e1b674556f` |
| Grouped, seven drafts | `c3fafc4e91adb33d62e5889990f1642c52c4ba1c196df761729867ba3e673871` |
| Confidence and routing counters | `76122247bf92a2b345a245f88972bfdaed4519ca12409ac85cbe6921a57f8b0b` |

## Engram ownership and attention accumulation

The Engram projection produces four keys and one value per token.
Projecting them into separate planes lets the reduce-scatter for each
plane use the same stripe boundaries as the residual streams.
Each rank gates just the rows it owns. The next projection can run
during the preceding plane's transfer. The layer already owns space
for all five planes. Removing the extra copy of that workspace saves
800 MiB per rank at 16,384 rows. The draft projection also reuses
the normalized input buffer after the target walk, saving 160 MiB.

The attention experiment reduced the main source from four partial
vectors per head to one. We compared the main source's normalized
result against FP64 on 256 queries from a 32K prefill, each with 16
heads, 512 selected keys and 512 output components. Each method read
the same BF16 queries and decoded cache rows.

| Main attention | RMS error | Maximum absolute error |
|---|---:|---:|
| Four splits | 8.666e-5 | 3.643e-3 |
| One split | 9.001e-5 | 3.642e-3 |
| One split with probability residual | 3.126e-7 | 1.368e-5 |

The plain single split increased RMS error. The compensated version
multiplies the value fragment by both the rounded BF16 probability
and its BF16 rounding residual. At 96 query rows the compensated
kernel took 48.3 µs on one GB10, compared with 77.3 µs for four
splits in the same sweep. These error measurements isolate attention
before the window merge and final rounding.

We also ran three cold probes per length on each of the following
four-node builds. The table gives median engine prefill seconds. The
first two builds matched on all six replies. The change to attention
altered four replies, including one earlier stop.

| Approximate tokens | Shared projections | With Engram scatter | With scatter and compensated attention |
|---:|---:|---:|---:|
| 8,192 | 1.565 | 1.505 | 1.411 |
| 32,768 | 5.271 | 5.042 | 4.670 |

| Build | Binary SHA-256 |
|---|---|
| Engram scatter | `205523533dc813e5a8141dbe96815a5411043821038bfb4f8e771911cd6b6562` |
| Attention input capture, excluded from timing | `6ceb2dc698f8b257ece4a9abe0d2a5831d5f5360b1daf58929104402f7e973af` |
| Scatter and compensated attention | `bad8518180d2408264dde0fb18b2f2460a1ba0c0af048911225e95a2008b68e4` |

These development builds used the base revision at the top of this
note. Binary hashes and operation streams agreed across ranks, process
swap and new swap-out pages were zero, and every cold probe reported
zero cached tokens.

### Combined build

We built both changes together and ran 96 tests across the attention,
Engram, model, tensor parallel and engine suites. All passed. These
include a comparison to FP64 with 0, 1, 15, 127, 257 and 512 selected
keys and a bitwise comparison of the full Engram projection and gate
with the plane layout, including disjoint subranges.

The combined build used binary SHA-256
`be0b87b9cec0fbdbcc31c474da78573a9a016283084af8cd3958e9353b42dcd8`
and the same base revision. We kept the five-position schedule, 6 GiB
prefix cache and 16,384-token idle prefill budget. All 68 cold probes
had zero cached tokens, and all six matching probes from the kernel
trial above reproduced their responses. All ranks agreed on the
operation stream and binary with zero process swap and zero additional
swap-out pages.

| Approximate input tokens | Median engine prefill, s | Last TTFT at 1 client, s | 2 clients, s | 4 clients, s | 8 clients, s |
|---:|---:|---:|---:|---:|---:|
| 512 | 0.312 | 0.413 | 0.489 | 0.751 | 1.244 |
| 2,048 | 0.697 | 0.697 | 1.141 | 1.733 | 3.134 |
| 8,192 | 1.410 | 1.526 | 2.640 | 5.049 | 9.834 |
| 32,768 | 4.639 | 4.669 | 9.181 | 18.467 | 36.825 |

Engine prefill uses three individual probes per length. The last
time to first token (TTFT) uses a separate statistic, the slowest
request in the first one-output-token burst at each concurrency.

The 75-request decode run passed the same binary, rank and swap checks.
Its mean engine rates were 89.6, 133.8, 161.2 and 208.7 tokens/s at
1, 2, 4 and 8 clients. Only eight responses matched the earlier paired
build. The change to prefill arithmetic also affects decode trajectories.
In a separate profile of eight coding requests the median 28-row replay
took 107.5 ms. Median gate and up time was 51.4 ms, and
median down time was 25.6 ms. We calculated the medians independently.

### Sharing the expert layout between prefill and decode

On four ranks each routed projection has dimensions 576 by 5,120
or 5,120 by 576. We rotated the two adjacent 32-code blocks of each
row into a strip of 16 rows, with the same permutation for their
scale bytes. This lets a prefill warp read a contiguous 512-byte
stage. The grouped decode kernel reads the strip directly and no
longer prefetches the next expert tiles. It also constructs the groups
of eight directly from the routes. The layout changes only in device
memory after the resident load.

Both development builds used seven proposals, 1.6 ms per verification
row, a 16,384-token idle prefill budget and 5 GiB of prefix cache. The
same 75 greedy requests produced identical replies. Each entry below
is the mean of the five engine decode rates in tokens/s.

| Expert layout and grouping | 1 client | 2 clients | 4 clients | 8 clients |
|---|---:|---:|---:|---:|
| Row-major, grouped from pairs | 91.2 | 135.2 | 159.9 | 220.5 |
| Tiled, grouped from routes | 96.5 | 144.3 | 172.0 | 238.8 |

In separate profiles with eight clients we compared 29-row replays.
We summed routed projection time within each replay before taking
the median. The 30 row-major replays took a median 105.25 ms overall
and 72.64 ms in the projections. The 25 tiled replays took 96.21 ms
overall and 64.13 ms in the projections. All 16 generated responses
matched between profiles.

Three individual cold probes per length also matched on all 12
replies with zero cached tokens. The table gives median engine
prefill seconds for the same inputs and output limits.

| Expert layout and grouping | 512 | 2,048 | 8,192 | 32,768 |
|---|---:|---:|---:|---:|
| Row-major, grouped from pairs | 0.329 | 0.699 | 1.425 | 4.686 |
| Tiled, grouped from routes | 0.321 | 0.687 | 1.368 | 4.506 |

The builds used the base revision above. The binary hashes and
operation streams agreed across all four ranks. Process swap and
new swap-out pages were zero.

| Build | Binary SHA-256 |
|---|---|
| Row-major control | `bf05969c32d5dc4fec4199dc738e49417c16fe4f47cc7f05e7613228e4ff6ea6` |
| Tiled prototype | `f731f4c340657c82071c38a618d54b651be28e080b06701ae9a06deb75b041da` |

### Keeping the four ranks in step

On longer decode runs the slowest two ranks sometimes spent hundreds
of additional microseconds between the same two reductions. The bursts
coincided with millions of pages scanned by Linux memory compaction.
GPU clocks stayed steady. We repeated the same seven-proposal build
with a 2 GiB prefix cache. No rank reported compaction on the repeat.
We kept the smaller cache for the next comparisons. These short runs
do not measure the effect of a smaller cache on a long-lived service.

The target and draft now both use the tiled expert layout. A second
representation of the target scales packs four exponents into one
byte. Codes 0, 1 and 2 represent the original E8M0 bytes 119, 120 and
121. Code 3 reads the original byte, so rare scales keep their full
range. The activation, route weights and FP32 accumulation are unchanged.
The cost on this checkpoint is 1,012.5 MiB per rank. Sharing temporary
storage between the down projection and the preceding Engram and
attention projections recovers that space on a long prefill.

With these changes, row ownership through the attention output and a
17,408-token idle prefill budget, the five greedy domains averaged
**98.9, 149.1, 178.2 and 248.0 engine decode tokens/s** at 1, 2, 4
and 8 clients. All 75 replies matched the build that tiled the draft
alone. This was a development measurement with the first binary below.

### Sharing the query and output projections across prompts

The encoder can keep all 64 heads for the rows a rank owns. Each
rank needs three more copies of the query and output projection
shards per encoder layer. Only the KV and compressor records travel
between ranks on each walk. The owner adds four BF16 output partials
in rank order in FP32, preserving the previous reduction order.
Grouping the projections across the whole block also avoids rereading
the same weights for every prompt. The causal lists, rotary positions
and cache writes still use each prompt's own position within its span.

In a separate cold sweep we grouped intersecting Engram page hints
before submitting reads to local storage. We also shortened the
expert gate and activation pipeline to three stages and removed its
redundant input prefetch. The final trial combined the grouped
projections with paired bulk segments on the two RoCE lanes.

| Cumulative change | Median engine prefill at 8K, s | Median engine prefill at 32K, s | Last first token at 32K × 4, s | Last first token at 32K × 8, s |
|---|---:|---:|---:|---:|
| Owner computes all heads per prompt | 1.174 | 3.961 | 16.171 | 33.108 |
| Grouped page reads | 1.137 | 3.871 | 16.243 | 32.783 |
| Shorter gate pipeline | 1.125 | 3.812 | 15.951 | 32.270 |
| Grouped projections and paired transfers | 1.125 | 3.769 | 15.274 | 30.946 |

Each median uses three individual prompts. The final two columns
measure client time to the last first token in one simultaneous burst
and include queueing. All 68 cold probes matched between the first and
last build, with zero cached tokens. All four ranks agreed on operation
streams and binary hashes, with zero process swap and no new swap-out
pages on the runs in this table. These development builds used the
same base revision as above.

| Build | Binary SHA-256 |
|---|---|
| Owner computes all heads | `d20d9c6cb7598c35e953f8b6ac029c03d44919a3beb8d9992bff07170e2040df` |
| Grouped page reads | `cc061b0ad6c8173a9560a98a721e055f9750cda3c6c6663bb8ff7c423d00b01c` |
| Shorter gate pipeline | `3c9e1e221e376fd0afadd2b52dce52634eec3d878354bb2c22cf53d4dcecd181` |
| Grouped projections and paired transfers | `6ff602002c0703986e058108a63c66f4299a611a29c00e7b4cb85ed2f35b8aeb` |

## Working set at seven drafts

When a rank runs all 64 heads for its own queries, a 96-query tile
writes two 12 MiB partials. That already fills the GB10's L2 before the
queries or keys. A 24-query tile puts the same 96 thread blocks on the
GPU as a 96-query tile with 16 local heads. In an isolated test with a
full window and 512 selected keys, both attention sources and the
fused output took 332 µs per 96 queries, down from 441 µs. All output
codes and scales agreed. The model-level improvement was smaller.

The graph engine adds the compact one-slot batch family before it knows
whether scheduling will disable compact batches. The physical slot
mapping skips this family, so its fixed, mixed and per-request graphs
had no users. Skipping their warm capture removed 16 executables and
about 475 MiB of allocation per rank. We also tried a 1 GiB snapshot
cache, retaining the full 1,048,576-token KV pool. Across the five
decode workloads, cold probes, repeat and changed-suffix requests, no
rank captured a graph after warm-up or recorded page compaction. The
two sets of 12 cache checks still produced nine and eight hits.

The shared FP8 expert can reuse a weight across six token rows and
an activation across four weight rows in registers. A warp still takes
the same successive 16-element runs and folds the lanes in the same
order. It leaves shared memory free for the routed expert kernels on
the other stream. We compared a prototype for six-route target passes
of four or more rows against the preceding build. The 75 greedy replies
agreed, including token counts and finish reasons. The table shows
mean engine decode tokens/s over prose, code, JSON, math and chat,
with 256 output tokens per request.

| Shared expert | 1 client | 2 clients | 4 clients | 8 clients |
|---|---:|---:|---:|---:|
| Staged runs | 98.2 | 148.7 | 178.3 | 248.4 |
| Register reuse | 97.8 | 148.9 | 179.0 | 251.2 |

A separate prefill experiment gathered the next group of Engram
rows in advance, hashing each prompt with its own history. At 32K
the last first token in a two-request burst arrived in 7.424 s
versus 7.711 s. With four requests it took 15.070 s versus 14.820 s
and with eight it took 30.562 s versus 30.629 s. The 68 cold responses
agreed, with zero cache hits. The mixed result warrants checking how
often the scheduler actually reuses that work.

These are development probes on revision
`ebb753abb3e1a4d9385ee52967fb01d7e4d9aab6` plus local changes. All
four processes had zero swap before and after each run, the host
swap-out counters stayed flat and the operation streams agreed.

| Build | Binary SHA-256 |
|---|---|
| Smaller attention tiles | `92a18e7ed2ef670d86e174012ff916fb78aaf10c81311990609145e05231e858` |
| Reduced capture set and staged runs | `d6287148427c74d64134679dcadf351ecef67fdcad950eca594bba88d3fd9993` |
| Register reuse | `ab8b1c6b343f300325e5a0ac225e072eb4e58f333a7f2cc59fca482084ea158f` |
| Reduced capture set and grouped Engram staging | `5c762765aed05205e7ad7d164126d843de36deb22b559330df62a0a79b5456d8` |

## Verification and prefetch at different batch sizes

A seven-proposal batch can have very different numbers of verification
rows from one pass to the next. We used the remaining output budget to
cap proposals and gave requests with more work left or fewer tokens
committed per pass more weight when assigning optional rows. Every
active request still gets the mandatory row. The trial used the same
per-row cost of 1.6 ms as the earlier seven-proposal runs.

To measure prefetch interference, we cycled through nine combinations
of 8, 16 and 24 thread blocks on all ranks, shifting the combination by
layer and step. We collected GPU timestamps on 1,945 passes. Relative
to 16 blocks in both windows, eight in both saved 60 µs per layer at
33–64 rows. At 1–8 rows, 24 in both saved 6 µs. At 20–32 rows it
helped to keep 16 beside the collective and use eight during attention.
At 9–19 rows we kept 16 for both. This profile also recorded 19 uses of
Engram rows gathered ahead of a group of prompts.

We then extended the paired projections to three and four 16-row
tiles. At 36 rows the two projection pairs together took about 114 µs
on one GPU, down from 148 µs when launched separately. The CUDA test
compared both pairs with the separate launches bit for bit through 64
rows, including the tails of each tile.

The table gives the mean engine decode tokens/s across five workloads
with 256 output tokens per request. Each development build ran the
same 75 greedy requests without the profiling code. Their replies,
token counts and finish reasons agreed. The small changes between
adjacent builds warrant repeat measurements.

| Change, cumulative | 1 client | 2 clients | 4 clients | 8 clients |
|---|---:|---:|---:|---:|
| Allocate rows by progress | 97.7 | 151.4 | 183.2 | 253.5 |
| Choose the prefetch grid by row count | 98.8 | 151.7 | 183.2 | 256.2 |
| Pair projections through 64 rows | 99.6 | 152.2 | 183.5 | 257.9 |

These probes used revision `ebb753abb3e1a4d9385ee52967fb01d7e4d9aab6`
with local changes. All ranks reported zero process swap before and
after each run, host swap-out counters stayed flat and the operation
streams matched.

| Build | Binary SHA-256 |
|---|---|
| Allocate rows by progress | `6b64412720ba594721b3d80ca55331a71f78543ec5932086ff04ee3d1c5eb0db` |
| Layer and staging counters | `9b92de4285dfd4669ac19bfd90487f1a061aaa7e0396473f6d940c20f64d248a` |
| Choose the prefetch grid by row count | `7f97d6081a6c15066f98235028b9358158c8c5aac5e7458c5d7175bd9f91979e` |
| Pair projections through 64 rows | `7764f0cce9f529610052fc03f33da3f1df7a80471a42571d0ed8046ec189b8af` |

## Router reuse and the two attention sources

The decode router reads a 384 × 5,120 gate. At 17–32 rows a warp can
compute four token rows against two experts, reusing both inputs across
the dot products. At 33–48 rows we use four experts and at 49–64 rows
we use eight tokens against four experts. Each dot keeps its original
FP32 accumulation order. The router test compares the scores, top six
expert IDs and routing weights on both sides of the dispatch thresholds.

The combined build also kept the main and window attention partials in
registers through the final normalization during native prefill. It
used the original compensated main probabilities, BF16 rounding points
and inverse rotary transform before producing the FP8 inputs to the
output projection. The test compares both the FP8 codes and the scale
bytes, including when staging overflows.

| Development run | 1 client | 2 clients | 4 clients | 8 clients |
|---|---:|---:|---:|---:|
| Paired projections | 99.6 | 152.2 | 183.5 | 257.9 |
| With register reuse in the router | 99.6 | 152.4 | 184.3 | 260.0 |
| Combined build | 98.3 | 151.0 | 185.1 | 260.5 |

Entries are the arithmetic mean of the five greedy engine decode rates
in tokens/s. All 75 replies matched. The combined run also changed
the progress weighting, the estimated verification row cost from 1.6
to 1.85 ms and the bulk pacing limit to 30 Gb/s per queue pair. The
differences between the last two rows include all of those changes.
The 68 cold replies matched the earlier fused attention trial.

## Single-client chat

We ran the 15 distinct chat prompts in the concurrency sweep one at a
time. Each had a 256-token greedy budget, with zero tokens served from
the prefix cache. The first prompt asks about CUDA graph replay. All
15 replies and the four other single-client workloads matched across
these runs.

| Development run | Chat mean, tokens/s | CUDA graph prompt, tokens/s | Mean ms/step | Mean tokens/step |
|---|---:|---:|---:|---:|
| Combined build | 72.64 | 66.43 | 33.08 | 2.41 |
| Compact attention partials at two and three rows | 73.11 | 66.81 | 32.87 | 2.41 |
| Same binary, 24 ms base and 3.5 ms per verification row | 73.79 | 67.49 | 31.02 | 2.29 |

The last row changes scheduling for this diagnostic only. Elapsed time
per step and tokens per step are arithmetic means of per-request
statistics. In isolation, using compact partials for three rows, 32
splits and 64 keys reduced the attention operation from 25.41 to
14.43 µs. The full 128-key window with eight splits went from 18.53
to 16.47 µs. Both matched the general path bit for bit.

In a separate run we advanced by one target token per step so every
position had a forecast, including positions normally skipped after a
successful proposal. Across 3,825 first proposals in the 15 chat
prompts, mean predicted acceptance was 70.7% and observed acceptance
was 70.5%. We excluded that instrumented run from the timing table.

These experiments used `ebb753abb3e1a4d9385ee52967fb01d7e4d9aab6`
with local changes. All four ranks agreed on operation streams with
zero process swap and no increase in host swap-out counters.

| Build | Binary SHA-256 |
|---|---|
| Register reuse in the router | `a6d729601a64cee3bc4f66931c847c298dd4b280de3095c093d783f6ee65571b` |
| Fused prefill attention trial | `fa6636a6a1d8a40c582c5a7e1e5dcefd6ad02dccfc90164e23760782e6e5c39c` |
| Combined build | `f17c8841b409e8909ff4a99c35b56e90f2d831dae5e33da3d3f26e8784194c52` |
| Compact partials for small batches | `efc5377d2abfab51efdb728d73e22f0b404613321e3fb10805e5e363914fee2d` |
| Forecast trace | `79c76c44bdc9e349a9a940f0b7d775142d60c565202369a7c8bc94a01e6c3bd8` |

## Choosing a depth for one greedy request

On the same four nodes, a one-row step took about 23.5 ms and each
additional row cost about 2.95 ms. The draft picker already finds the
two highest scores on each rank. Its 36-bit field for an FP32 score has
four spare bits, enough to send the local gap in quarter-logit units up
to 3.75. Each rank can then compare the winner's local runner-up with
the highest score on every other rank. The winner and its score stay
exact.

We estimated acceptance from the confidence head and this margin on
seven of the teacher-forced prompts, excluding the CUDA graph prompt.
For each depth we divided the expected emitted tokens, including the
guaranteed token, by the estimated step time. These development means
include the calibration prompts. The separate eight-prompt check below
uses new inputs.

| Single-client trial | 15-prompt mean, tokens/s | CUDA graph prompt, tokens/s | Mean ms/step |
|---|---:|---:|---:|
| Calibrated depth, seven proposals | 75.45 | 69.45 | 30.89 |
| Also hint three proposed tokens during drafting | 73.24 | 67.67 | 31.82 |
| Calibrated depth with a six-bit draft vocabulary projection | 75.32 | 69.42 | 31.00 |

All 15 greedy replies and the four other single-client replies matched
the control. The extra hints increased the time per step. The six-bit
draft projection took 575 µs for seven rows in isolation, with no gain
on the chat workload. We retained the original projection.

For a separate check we disabled prefix caching, repeated the CUDA
graph prompt seven times and then ran eight new chat prompts. The
calibrated build averaged 69.52 tokens/s over the repetitions and
72.92 on the new inputs. Loading the two 732 MiB scale regions on
startup gave 69.86 and 72.56, respectively. The responses matched
across both runs, and all seven repetitions took 123 steps. The mixed
result gave us no reason to add a scale preload to cold boot.

| Trial | Binary SHA-256 |
|---|---|
| Calibrated depth | `ffe831ae3d26629ddf8e3db8f040d9cebec21246e8ebb19851481575e665b20b` |
| Additional Engram hints | `74c47a8194b498cf98ebec046f56e0479e51c7cc942b1c7437fb1fdde486247c` |
| Six-bit draft projection | `34becfd2457c68e3f3585181a141c10c6781a57613e33df164563923142b350a` |
| Preload Engram scales | `431f702e79e7f2a0cc467dd1d6794285f87c0a1e4fe3ce6630d22043cdb2eafe` |

### Reducing the work of the draft model

The depth decision saves work in the target model. The draft model
still projected a block of seven positions after every verification.
The draft attention is noncausal within the block, so shortening the
block can change its first prediction. We collected forecasts at five
additional widths, two through six, at all 4,845 token positions across
the 19 development prompts. The trace aligned all 96,900 additional
forecasts with the original target walk. We used that trace to estimate
the number of verification steps before timing each candidate live.

The selected rule drafts one more position than the number of input
rows just verified, capped at seven. The input rows include the pending
token. After a zero-depth step, a request can therefore grow back through
two, four, six and seven proposals. Verification only uses the fresh
prefix, including when a request joins a batch. The confidence head and
the Markov bias can also run concurrently since both read the same token.

| Draft width for one request | 15-prompt mean, tokens/s | CUDA graph prompt, tokens/s | Steps on that prompt |
|---|---:|---:|---:|
| Three through three input rows, five at four rows, seven thereafter | 76.44 | 71.17 | 120 |
| Four through four rows, seven thereafter | 76.46 | 70.40 | 121 |
| Input rows plus one, capped at seven | 76.51 | 73.17 | 118 |
| Same rule with concurrent confidence and bias | 77.01 | 73.35 | 118 |

With prefix caching disabled, the last two builds averaged 73.04 and
73.27 tokens/s over seven repeats of the CUDA graph prompt, then 73.63
and 74.12 over the eight new chat prompts. Each build reproduced the
control's text, token count, finish reason and status on all 34 requests
including the sweep and four other domains. All four operation streams
agreed within each run. Process swap and the change in host swap-out
counters were zero on all four ranks. These probes used revision
`ebb753abb3e1a4d9385ee52967fb01d7e4d9aab6` with local changes.

| Trial | Binary SHA-256 |
|---|---|
| Three, five or seven positions | `1cded8e30beacbe3b3279c021dd60e2271c3f87d0f1dc37d781ba91edd930924` |
| Four or seven positions | `f299fe73c2f6feb00b0346912e363e1cfc6786548f22d1a887563032a61c4d4e` |
| One additional position | `cb27a3e5dc6d1cdaf4adccf30adf8fb945963392f11ba7020950f694aa47f19d` |
| One additional position with concurrent heads | `27592a91794b27f80f56002ea198bbfbf714e7b46e76441af97c798dd0414806` |

### Sharing projected columns during decode

Every rank used to read all 1,280 query and 512 latent weight rows
from the first attention projection. For up to eight decode rows we
gave each rank 320 query and 128 latent components. A single gather
exchanges the four runs before normalization. The draft input
projection can use the same exchange for up to 16 input rows, with
1,280 components per rank. The weight files and the in-memory weights
are unchanged. The projection uses the same K split as the full
matrix. Both normalizations reconstruct the original sequence of
products and sums directly from the gathered columns.

The first small gather stalled during warm-up. A partitioned gather
uses the flag kernel even at sizes where an ordinary write uses a
different grid. The host was waiting for more ready blocks than the
kernel launched. After correcting the block count, a separate
four-node test checked 16 shapes across nine replays each, both
in-place and out-of-place. All four ranks matched the expected bytes.
The CUDA tests separately check that reassembling projected columns and
normalizing the gathered tensors reproduce the full-width kernels bit
for bit.

| Development build | Seven repeats, tokens/s | Eight new prompts, tokens/s | 15-prompt sweep, tokens/s | Five domains, tokens/s |
|---|---:|---:|---:|---:|
| Width rule with serial confidence and bias | 73.04 | 73.63 | 76.51 | 100.91 |
| Also distribute attention input columns | 74.16 | 74.46 | 76.75 | 101.14 |
| Read columns in the norm, split the draft projection and overlap confidence | 75.20 | 76.44 | 79.01 | 103.89 |
| Integrated build with direct draft normalization | 75.05 | 75.69 | 79.09 | 103.86 |

These are single-client greedy engine decode rates for 256 output
tokens, with no prefix hits. All 34 replies in each trial matched the
controls. Operation streams agreed across all ranks, with zero process
swap and no increase in host swap-out counters.

We profiled the third row separately. Over 181 three-row steps, the
40 backbone input projections through normalization took 2.018 ms per
step, including communication. The next projection took 0.793 ms.
On an earlier build with replicated inputs and a full-width draft,
189 three-row steps averaged 1.753 and 1.241 ms respectively. Reducing
the first projection's prefetch leaves more time for the next one.
The draft input projection through normalization fell from 0.376 to
0.147 ms. The profile includes other changes to speculation and step
composition. The timing table uses uninstrumented runs.

| Build at `ebb753abb3e1a4d9385ee52967fb01d7e4d9aab6` plus local changes | Binary SHA-256 |
|---|---|
| Distributed attention inputs | `ff10b70ea749e453d63ff6a13989265f4009df0321057feea2cc981fbbf2eecc` |
| Combined projection trial | `c1918ae1140c37cc57747e92b2dab8d93e7dc0a22c8cbd76a3809fd25747fede` |
| Direct draft normalization | `e8154c280ee6ed508cdeb74f2a0ee9e11a0614771d1f2ccc026c6004bef96f58` |

### Short verification batches

The local top-two margin is available for every request in a greedy
draft batch. The picker publishes it from the corresponding request in
each proposal slot. A later pass without draft scores clears the old
margins. This lets batched verification use the same confidence
calibration as a single client.

At three tokens the shared expert used 283.6 µs together with the
routed experts, down from 286.6 µs in a replay with 14 distinct experts.
At four tokens and 16 distinct experts the times were 322.0 and
328.3 µs. The short shared projection keeps four token rows in
registers per warp and launches 48 blocks. The longer form still uses
six rows and 32 blocks.

At three tokens the two 1,024-column attention output groups took
17.35 µs with four warps per block and 12.86 µs with eight. Cycling
through 40 matrices gave 43.54 and 40.98 µs respectively. These
microbenchmarks used synthetic weights with the same K split in each
case. The quarter-width input projections still use four warps.

We also skipped the indexer's query and head-weight projections at
the regular selector when every visible entry fit in the selection
budget. The index keys remain available to later steps.

| Single-client development check | Mean engine tokens/s | Median |
|---|---:|---:|
| CUDA graph prompt, seven repetitions | 75.59 | 75.73 |
| Eight new chat prompts | 76.70 | 76.46 |
| Fifteen chat prompts from the concurrency sweep | 80.25 | 77.70 |
| One prompt from each of five domains | 104.14 | 113.45 |

The first CUDA graph reply ran at 74.64 tokens/s. Every repetition
took 118 steps. All 34 replies matched the controls with zero cached
prompt tokens. The five-domain row includes the first chat from the
sweep. The build used `ebb753abb3e1a4d9385ee52967fb01d7e4d9aab6`
plus local changes, binary SHA-256
`50866a26ccaeba3d214af0c659854a64517e1dc9c036d3cbedf6e02345c03a4b`.

### Updating and projecting the residual in one pass

A three-row verification step runs the residual projection 86 times.
Each warp can update its own 64 columns of one output stream while
the coefficient weights load into shared memory. It writes the rounded
BF16 values to the next residual buffer and uses the same bits in
the projection. This removes a launch and a second read. A draft tap
or an Engram gate can consume the updated residual before the next
projection. In those cases the walk still updates the streams
separately.

We rotated through 32 inputs and took the median of 15 groups of 64
launch sequences on one GB10. The times include the update and the
projection up to the partial sums. The updated streams and every
defined partial matched bit for bit.

| Verification rows | Separate, µs | Combined, µs |
|---:|---:|---:|
| 1 | 6.15 | 4.09 |
| 3 | 6.91 | 4.12 |
| 4 | 7.22 | 4.10 |
| 8 | 8.17 | 4.12 |
| 12 | 8.20 | 6.12 |
| 16 | 9.91 | 7.79 |

We checked the full path on four nodes with an idle prefill budget of
17,408 tokens. Each boot used the same warm-up, prompts, order, greedy
settings and 256 output tokens. The C1 through C8 columns are the
arithmetic means of engine decode tokens/s for prose, code, JSON,
math and chat. The first chat column isolates the first use of the
CUDA graph prompt on that boot. It took 118 verification steps in
each build.

| Cumulative change | First chat, tokens/s | C1 | C2 | C4 | C8 |
|---|---:|---:|---:|---:|---:|
| Grouped prefill transfers and short verification batches | 73.78 | 103.92 | 153.77 | 186.70 | 264.58 |
| Stream activation reads and simplify small expert batches | 73.49 | 103.62 | 153.42 | 186.16 | 264.99 |
| Combine residual update and projection | 74.70 | 104.44 | 154.19 | 186.86 | 265.61 |

All 75 greedy responses and 68 cold responses matched between the
last two builds. On the combined build, seven later repetitions of
the same chat averaged 76.24 tokens/s and eight new chat prompts
averaged 77.21. Every chat reported zero cached prompt tokens.
The first and repeated runs differ in which Engram pages are already
in the operating system's page cache. In a separate profile before
combining the operations, the first table exposed 0.77 ms of waiting
per step on the first reply and about 0.01 ms on each of two repeats.

| Build at `ebb753abb3e1a4d9385ee52967fb01d7e4d9aab6` with local changes | Binary SHA-256 |
|---|---|
| Short verification batches | `65fea339f6f3aa3550074264c90b03249ef525f1dd091aa90829081fa94f3d72` |
| Streaming activation reads | `93fb9b5a032924b667127b79264a0d308e47f5fd26a9a989d34e885d1915072a` |
| Combined residual update and projection | `4954aab873d2d816d9860dcb3af642bb15068cac5f6339565667947c65b04fe3` |

### Four-rank verification through 16 rows

We replayed five greedy prompts at 1, 2, 4 and 8 clients. Each client
requested 256 tokens. The chat column is the first single-client chat
request after the other four domains. The other columns average the
five domains' engine decode rates at each concurrency. A step can
accept multiple proposed tokens.

| Development build | C1 chat, tokens/s | Steps | ms/step | C1 | C2 | C4 | C8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Before calibrating the one-client schedule | 66.27 | 127 | 30.30 | 98.29 | 151.04 | 185.08 | 260.50 |
| Calibrated schedule and fused residual update, three boots | 75.00 | 118 | 28.81 | 103.95 | 153.40 | 185.62 | 264.32 |
| Also split the attention input projections through 16 rows, one boot | 74.96 | 118 | 28.83 | 104.59 | 155.79 | 188.22 | 265.51 |

The first and last builds returned the same text on all 75 requests.
Verification took nine fewer steps on the chat prompt. The 16-row
change targets four clients, where verification frequently exceeded
the old eight-row limit. Each rank computes a quarter of the query
and latent columns, then gathers the four contiguous results before
normalization and rotary embedding. The prefetch path uses the same
row limit. CUDA tests compare the gathered and contiguous results
bit for bit at five and sixteen rows.

| Build | Source revision | Binary SHA-256 |
|---|---|---|
| Initial chat control | `ebb753abb3e1` with local changes | `f17c8841b409e8909ff4a99c35b56e90f2d831dae5e33da3d3f26e8784194c52` |
| Three-boot control | `718906f65534` | `f993e80179364e491cf39c7fec3cde8efe27a65ded24eb277cb785a40e3b1c89` |
| 16-row projections | `718906f65534` with local changes | `103d57262f206be5b532bbb85ed57079130fae4c0cc73ae3ee3836a18b3c3d5c` |

### Short prompts and cold Engram reads

The scheduler started a 519-token prompt with 256 tokens. The second
chunk repeated the encoder walk. Starting with a 1,024-token budget
lets this prompt run in one pass. A separate limit split a 33,466-token
prompt at 17,408 even on a server with a 33,792-row workspace. The larger
workspace now permits one regular span of 33,792 tokens. Smaller
allocations retain the previous cut grid.

We also found a redundant lookup. One chunk staged 16,000 rows ahead
of time. The next walk could include another 58 rows after its prefix
snapshot, so it discarded that work and gathered 16,058 rows. The
prediction now uses the same suffix and budget checks as the advance.
If the batch changes, the consumer still checks the exact spans before
using staged data.

On a fresh boot, the first Engram lookup can still wait for local NVMe.
The loader already reads every byte of the local file to verify it.
Leaving 8 GiB of its final pages in the OS cache triggered memory
compaction on the busiest node. With 4 GiB on the first table, no rank
recorded direct reclaim or compaction during this trial. The page
budget changes the eviction hint without changing the checksum,
filename or layout.

| Four-node development trial | 512 | 2K | 8K | 32K |
|---|---:|---:|---:|---:|
| 16-row projections, 33,792-row workspace | 0.387 | 0.490 | 1.189 | 3.519 |
| Larger initial budget and cut grid, immediate HTTP wakeup, 4 GiB of reclaimable table pages | 0.311 | 0.458 | 1.072 | 3.412 |

These are seconds to the first token of the first single-client probe
at each length, including HTTP delivery. Both runs used the same prompt
sequence and had zero cached prompt tokens. The second trial used
`718906f65534` with local changes, binary SHA-256
`f4f958e735457de539547f5663cdc79ccba78ba03ecae33066ad34d10239aa4f`.
All 75 greedy replies and 68 cold responses matched the control.
Identical repeats and prompts with a changed suffix reused the same
number of cached tokens. The results above cover one boot per build.
