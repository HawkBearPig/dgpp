# Ergo TP4 attention projections and verification tails

The [four-rank Ergo v2 deployment](../../deploy/cluster_ergo_exl3-3.08bpw-v2_w4.example.json)
has 8,192 hidden channels. Each rank projects 2,560 query, key and value
channels into FP32 and maps 2,048 attention channels back to 8,192 BF16
outputs. Both projections use 5- or 6-bit EXL3 weights.

## Preserving the target arithmetic

* At 1–16 rows the two attention projections can stage three windows
  instead of four. At 17–32 rows they can stage two. This reduces shared
  memory per block. The weight stream, rotations, K partitions, partial
  sums and final conversion stay in their original order.
* On prefill, work across 128-row tiles of the FP32 projection. A tile
  accumulates each split separately, then folds those sums in the same
  order as the separate split blocks. The 1,024-row attention walk fits
  in two 512-row launches. Using all 640 rows of space in the first
  launch would leave only 384 for the second. The counters remain at the
  front of the existing workspace. Small workspaces and incomplete tiles
  use the split kernel.
* DSpark verifies one anchor token and a prefix of its draft. On this
  deployment a single request can use 1, 3, 6 or 8 target rows. Given
  five tokens left, a six-row graph can finish the request. Three rows
  cannot. Keep the six-row and cheaper options and let confidence decide
  among them. Apply this limit only to a lone ordinary greedy request
  under the adaptive four-rank, seven-draft policy. Batched requests
  already have a separate budget rule. Sampled slots, grammar, penalties,
  log probabilities and token biases keep their existing decisions.

Run the verify schedule unit tests and the CUDA `exl3_gemv_test` dense
prefill cases when changing these paths. Test both output types against
128-row calls at the same workspace size. Include padded strides, an
incomplete final group, the 16/17-row boundary and the minimum workspace.
An output comparison at BF16 precision alone can miss differences in the
FP32 QKV path.

## Warm projection times

The local GPU Lab comparison against `d7731cdefe2d` used the same kernel
library as the candidate service (SHA-256 prefix `2c40a782251126cf`).
The harness ran the frozen and new launchers on identical weights and
inputs. Isolate the CUDA objects' weak dispatch symbols as well as their
public names when linking both arms into one executable. Check the actual
dynamic shared memory passed to each launch. For example, three 5-bit QKV
rows used 58,368 bytes before and 43,776 after.

All 34 target cases cleared the 3% time reduction in each of four pairs.
The smallest reduction was 6.50% for 32-row 6-bit QKV. The largest
single-pair slowdown among the 18 protected cases was 1.42% for 1,024-row
5-bit O, within the 5% budget. All outputs matched bit for bit.

| Site | Bits | Rows | Reference µs | Candidate µs | Least time saved in any pair |
|---|---:|---:|---:|---:|---:|
| QKV | 5 | 3 | 36.68 | 32.55 | 11.11% |
| QKV | 6 | 32 | 52.53 | 49.02 | 6.50% |
| O | 5 | 3 | 28.31 | 24.08 | 14.29% |
| O | 6 | 25 | 39.38 | 33.68 | 14.45% |
| QKV | 5 | 526 | 659.18 | 436.38 | 33.62% |
| QKV | 6 | 1,024 | 1,277.19 | 800.41 | 37.21% |

These medians cover a warm projection and its input rotation. Expert
products, collectives and the vocabulary head still account for most
of a [decode step](ergo-decode-profile.md).

## Why keep the split sums

A separate development build accumulated each full 512-row QKV tile
continuously across K. On real rank-zero matrices with synthetic BF16
inputs, local error looked small. The reference used the original
split order. Timings used 12 alternating measurements of three launches
each on one GB10. Positive time saved is relative to the ordered tile.

| Layer | Bits | Rows | Changed FP32 elements | Relative L2 error | Max absolute error | Time saved |
|---|---:|---:|---:|---:|---:|---:|
| 48 | 5 | 512 | 1,306,633 / 1,310,720 | 8.17e-6 | 4.34e-5 | 0.43% |
| 48 | 5 | 1,024 | 2,613,192 / 2,621,440 | 8.17e-6 | 4.48e-5 | −0.42% |
| 3 | 6 | 512 | 1,306,669 / 1,310,720 | 8.18e-6 | 5.05e-5 | 1.04% |
| 3 | 6 | 1,024 | 2,613,231 / 2,621,440 | 8.17e-6 | 5.10e-5 | 1.15% |

At the model output, compare the last prompt row at fixed prefixes before
any continuation can diverge. Join all four vocabulary shards and compare
every FP32 logit, including the low-probability tail. Compute KL in nats
from the reference to the trial distribution and total variation as
half their L1 distance.

With the ordered tiles and shorter decode staging buffers, all 5,767,168
FP32 logits matched the reference bit for bit across 22 prefixes. The
service emitted the same 22 first-token IDs.

The nine eligible cold prompts contained 526, 673, 763, 1,046, 1,546,
2,075, 3,100, 4,222 and 8,291 tokens. Continuous accumulation changed
2,359,293 of 2,359,296 logits and five of nine first tokens. Mean KL
was 0.34681 nats and maximum KL was 0.66123. Mean total variation was
0.27053 and maximum total variation was 0.53608. All thirteen short
controls bypassed the change and matched exactly. These fixed-prefix
observations do not measure task accuracy. The continuous accumulator
is excluded from the deployment.

### Where a rounding change grows

For the 526-token prompt, the first projection's relative L2 error
was between 7.59 and 7.72 parts per million across the four ranks.
The first routed layer already changed the selected expert sets of
seven rows. Changing the sum order in layer 0 alone gave a next-token
KL of 0.18228 nats. A small local tensor error can cross a routing
boundary and change the rest of the forward pass.

To isolate this effect, reset the prefix cache, keep the 512-row tile
geometry and use a continuous accumulator in exactly one layer per
forward. Restore the original sum order everywhere else. On two cold
prefixes each control reproduced all 262,144 saved logits bit for bit.
The rows below group 64 separate interventions by zero-based layer
number. KL is averaged over the eight interventions in the row. The
counts are the number of interventions that changed the greedy token.

| Layers | 526 tokens, KL | Changed | 763 tokens, KL | Changed |
| --- | ---: | ---: | ---: | ---: |
| 0–7 | 0.417209 | 4 | 0.398987 | 6 |
| 8–15 | 0.418424 | 5 | 0.457953 | 8 |
| 16–23 | 0.164392 | 1 | 0.275155 | 7 |
| 24–31 | 0.150436 | 7 | 0.138347 | 5 |
| 32–39 | 0.038136 | 2 | 0.035357 | 1 |
| 40–47 | 0.025593 | 1 | 0.023510 | 3 |
| 48–55 | 0.003354 | 0 | 0.013839 | 0 |
| 56–63 | 0.002119 | 0 | 0.000248 | 0 |

Layer 13 on the first prefix reached 1.22549 nats. The simultaneous
changes in the next table are separate measurements. KL values from
individual layers do not add. For FP8, encode and decode each group of
128 BF16 values with its own absolute-maximum scale. Apply the round
trip after writing sliding-window keys and values or after gathering
expert activations before the down projection. Full attention retains
the deployment's FP8 KV format. These probes isolate precision effects
and leave the storage and network traffic unchanged.

| Variation | 526 tokens, KL | 763 tokens, KL | Changed out of two |
| --- | ---: | ---: | ---: |
| Continuous QKV throughout | 0.661232 | 0.565788 | 2 |
| Continuous QKV in layers 56–63 | 0.015783 | 0.000419 | 0 |
| FP8 sliding KV throughout | 1.104955 | 0.356095 | 1 |
| FP8 sliding KV in layers 56–63 | 0.002916 | 0.035686 | 0 |
| FP8 expert activations throughout | 0.847867 | 0.231640 | 2 |
| FP8 expert activations in layers 56–63 | 0.003292 | 0.000522 | 0 |

Even restricting FP8 sliding KV to the last eight layers moved 10.49%
of the probability mass on the second prefix. Two unchanged top choices
give very little evidence about sampled output, long contexts or
generation quality. None of these approximations is enabled.

## Two different vocabulary operations

The target's vocabulary projection streams a 65,536 by 8,192 matrix
per rank. The example deployment already uses lossless BF12 here.
In an isolated rank-zero comparison on the real shard with synthetic
BF16 inputs, the BF12 MMA kernel took 3.50 ms versus 4.60 ms for BF16
at three rows. At 32 rows it took 3.67 ms versus 4.63 ms. The FP32
results matched bit for bit at 1, 3, 6, 8, 12, 16, 24 and 32 rows.

The English-code DSpark pack has its own 4-bit EXL3 head. After that
projection, its Markov bias uses two BF16 tables. For each proposal the
previous token chooses one predecessor vector. Each possible successor
receives a 256-term dot product added to its logit, before top-K
selection. Each rank holds 38,016 successor rows.

The loader can interleave 32 successive rows in pairs of BF16 channels.
The resulting table has shape `[rows / 32, 128, 32]` in 32-bit words.
A warp reads adjacent pairs across 32 successors. A lane walks its
successor in the original channel order and reuses each pair for up to
four requests. The host packs directly into staging memory once, with
the same number of device bytes. This path is confined to whole tiles
of a sharded rank-256 Markov table for a draft with its own head.
Other draft formats keep their original layouts.

### Local bias comparison

Use the release's predecessor table and the rank-zero shard of the
successor table. Compare all FP32 biased logits before timing. For a
block, issue seven bias kernels with separate predecessor IDs and base
rows. Sweep 192 MiB before a block to displace the table from cache.
For the hot control, repeat the block eight times without the sweep.
Neither measure includes top-K selection or network time.

| Requests | Original BF16, µs | Interleaved BF16, µs | BF12 probe, µs | Hot interleaved BF16, µs | Hot BF12 probe, µs |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 342.46 | 294.62 | 273.12 | 129.45 | 143.46 |
| 2 | 411.36 | 313.07 | 287.90 | 141.33 | 157.83 |
| 3 | 487.09 | 329.89 | 304.27 | 157.40 | 172.09 |
| 4 | 569.06 | 386.78 | 320.74 | 207.59 | 186.46 |
| 8 | 898.77 | 442.59 | 434.37 | 278.45 | 299.10 |

The four-pair GPU Lab comparison of interleaved against original BF16
passed on GB10. Worst-pair improvements for one through four requests
were 13.30%, 23.22%, 31.60% and 31.67%. Each sample was a median of
eleven timings. The eight-request guard and all hot controls improved.
Run `dsv41_dspark_test` for the independent host FMA check and
`ergo_draft_test` for sharded draft agreement.

The BF12 experiment encoded this same table, interleaved its exponent
and sign/mantissa streams by warp, and expanded them inside the ordered
dot products. Including escapes and metadata, it used 14,910,768 bytes
versus 19,464,192. Both variants reproduced all 4,790,016 checked FP32
values. The compressed table was faster after eviction. When hot, its
one- to three-request timings were 9–12% slower than interleaved BF16.
The implementation keeps the successor table in BF16. A bias-kernel
gain is only a small part of an entire decode pass.

The release screen compared `19997127b5e3` with `4085a61b06cb` at
the original 2,048-token chunk size. Chat decode changed by −0.32%
and +0.07% at one and four clients. JSON changed by +0.15% and +0.01%.
The eight phases used the same pass counts, verifier rows and accepted
draft counts, with all 1,926 emitted IDs matching by phase across decode
and cold probes. This missed the 1% service goal. The isolated result
does not establish higher serving throughput.

## Holding decode work fixed

Use `ergo_forward_check --verify-replay` to compare warm graph variants
at the same depths. The example expects a file of comma-separated
prompt IDs and an English-code DSpark checkpoint directory visible on
each rank. Use a new output directory per build.

```sh
scripts/fabric_ergo_forward.sh \
  --config deploy/cluster_ergo_exl3-3.08bpw-v2_w4.example.json \
  "$OUT" 4 "$IDS" --draft-dir "$DRAFT" --bf16-weights bf12 \
  --kv-dtype fp8 --collective-transport flag --ergo-activation-gather \
  --max-tokens 256 --decode-rows 32 --requests 1,4 --warm-captures \
  --graph-steps 40 --mtp-schedule --schedule-options 4 \
  --schedule-row-ms 9.5 --schedule-base-ms 46.3 --verify-replay 0,2,5,7
```

The sequence repeats from the start for each live count. A depth of
zero verifies just the anchor. Depth seven verifies eight rows per
request. Use a common depth for the batch and greedy selection with
lookup off. The engine checks its scalar histogram or batch replay
counters after each timed step. An unsupported depth, a fallback to a
different shape or a late capture fails the run. The fabric report
checks every rank's pass sequence, physical row counts, committed totals
and token IDs, and prints the rank-zero median by shape.

Compare the token IDs and commits per pass between builds before
interpreting step times. A different proposed token can change the next
prefix even at identical graph depths. An adaptive serving run is still
needed to measure the chosen depths, accepted tokens and throughput.

## Larger idle chunks for long prompts

For a throughput-oriented cluster that can give up context capacity,
the following three engine fields reproduce the development profile.
Keep the template's other settings. Check available memory on every
rank before raising either the pool or the chunk size.

```json
{
  "kv_capacity": 327680,
  "prefill_chunk_tokens": 4096,
  "prefill_idle_floor_tokens": 4096
}
```

For this comparison both arms used the same projection build
(`19997127b5e3`, before the draft-table layout change) and the same
327,680-token pool. The reference used 2,048 for both prefill settings.
The 589,824-token pool in the deployment example was outside this test.
On rank zero the larger chunk increased the memory plan from 111.38 to
111.97 GiB before driver records. A client arriving during an idle
prefill can also wait for a longer chunk. This comparison did not
measure mixed-arrival latency.

Two fresh pairs in opposite order tested cold prompts and chat and JSON
decode at 1, 2, 4 and 8 clients. Each boot used two repetitions per case.
The 4K and 8K prefill goal passed the 1% minimum in both pairs. All
other primary and wall metrics stayed within the 3% regression budget.

| Cold case | Pair 1, seconds | Pair 2, seconds | Smallest time saving |
| --- | ---: | ---: | ---: |
| 4,124 and 4,185 tokens | 4.897 → 4.471 | 4.893 → 4.468 | 8.68% |
| 8,221 and 8,262 tokens | 9.425 → 8.553 | 9.408 → 8.574 | 8.87% |

Eight-client JSON decode had the weakest pair, down 2.32% from 93.75
to 91.57 decode tokens/s. It rose 0.74% in the reverse pair. The 2K
case already nearly fits the smaller chunk. A separate screen requiring
both 2K and 8K gains missed its 2K goal (+0.65%). Keep the original
chunk for deployments prioritizing context size or prompt arrivals.

Every boot agreed on 5,768 emitted token IDs by phase, including cold
prompts. The independent 22-prefix full-logit check also matched the
smaller chunk bit for bit. These are development results on four GB10s.

## Repeating the comparison

Use the target snapshot `4e6532c07de6` and English-code DSpark snapshot
`9fc9ead0bbf8` with the same GPU, clocks, four-rank placement and engine
options for both builds. The measurements here are development checks on
GB10, CUDA 13.0 and driver 580.173.02 with a 327,680-token FP8 pool.
The 589,824-token template left 0.42 GiB on rank zero in the startup
plan, below the experiment's 1.85 GiB free-memory reserve. The template
itself requests no extra reserve. Use the [campaign procedure](../benchmarks.md)
to establish service numbers at deployment capacity.

1. For the local comparison, load the attention matrices of layers 48
   and 3 from rank zero, in that order. For each layer visit QKV then O.
   Generate BF16 inputs from `std::mt19937(1228)` by dividing integers
   from `int(rng() % 257) - 128` by 128. Use the production strides and
   10 MiB plus 1 KiB of workspace. Test 1, 3, 8, 16, 17, 25, 32, 33,
   128, 511, 512, 526 and 1,024 rows in order. Compare every output bit
   against the frozen release launcher before timing. Alternate arm order
   across pairs. After five warmups take the median of nine CUDA event
   intervals, each divided by its launch count (48 through 32 rows,
   20 through 128 rows, five above that).
2. For quality, record the final FP32 logit row before sampling on all
   four ranks, with one output token and no prefix hits. Check input
   hashes, positions, contiguous coverage of all 262,144 vocabulary
   entries, finite values and agreement with the emitted token.
   Use `serve_prefill_probe.py` with seed 7, tag `ergoShadow`,
   `--no-think` and lengths 512, 2048, 8192, 128, 256, 384, 768, 1024,
   1536, 3072, 4096 and 640. Add the first two chat, JSON, math, code
   and prose inputs from `serve_load.py`, each prefixed by
   `Reference ergoShadow-{class}-{index}. ` with a zero-based index.
3. Remove the logging code for service timing. Launch each binary in a
   fresh world, check the binary and process IDs on every rank, require
   zero process swap and match the four operation streams. Compare
   greedy text, token IDs, usage and finish reason before comparing
   decode tokens per second. Check that all prompt tokens were computed
   in the cold prefill probes. Keep wall-clock time separate.
