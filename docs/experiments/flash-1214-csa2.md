# DeepSeek V4.1 Flash 1214 on four GB10s

At **529,946 input tokens**, engine decode throughput rose **9.77%**
when the baseline ran first and **7.17%** when the edit ran first.
Each run generated the same 128 tokens in 64 decode steps.
Cold prefill took 0.75% and 1.14% less time. At
roughly 33K tokens the three-sample cold medians improved by 3.84%
and 1.86%. Short-prompt decode differences stayed below 1%.

All 51 replies matched across the four boots. We kept the original
precision after testing two shortcuts on actual expert activations.

## Performance decision

The selection kernels met the performance goal across all 20 cases in
four pairs with zero byte differences. The serving screen required 1%
higher engine decode rates for every short code and prose case plus 1%
less prefill time at both 8K and 32K. It missed that goal. Single-client
prose was 0.33% slower on the first pair. An additional reverse-order
pair checked the direction of the changes without changing the goal.

The 2K cold-prefill result crossed the 3% protection limit in the
reverse-order pair. The 2,088-token input determined the median in both
pairs. It went from 568.4 to 517.4 ms and from 518.4 to 548.2 ms.
Both runs used the same prefill budget and missed the prefix cache.
The other two inputs in that bucket moved by at most 6 ms within a
pair. To isolate this variability, repeat the same three inputs on
fresh boots while recording per-rank Engram I/O waits and the prefill
kernel timings separately.

## Four-rank development comparison

On 2026-12-28 we tested the four-rank MXFP4/FP8 example at
`01f620d869252b86d9a78be391cba3bd1038f06c`. The 1214 checkpoint was
`1589ebaad349c28fa53ee02584ff0b48c1728522`. The model's attention budget,
bounded prefill, DSpark schedule, numerical formats and cache settings
stayed fixed.

We used the shipped
`deploy/cluster_deepseek-v4.1-flash-1214_mxfp4-fp8_w4.example.json`
on four GB10s with two RoCE rails. The baseline ran first in pair 1.
The edit ran first in pair 2. Each server boot used the same prompt
order, warm-up and port. Every rank ran the intended binary, reported
zero process swap before and after the probes, and logged the same
operation stream as the other ranks. Cold probes recomputed every
prompt token. All 51 prompt hashes, response texts, token counts and
finish reasons matched across the four boots.

One host's system-wide swap-out counter rose by 188 pages on the first
baseline run and three pages on the second edited run. The counters
cannot attribute these pages to a process. The per-process swap checks
above were taken in the serving ranks' swap-limited scopes.

* Baseline SHA-256 `c9ae8b7fcc8079e36b5a1073453176247b6ba6cef6d98fa0ac563bff38673e1c`
* Edited SHA-256 `356e6dc1fb7068c6217c8fa694eaf1ec27f5df802bcd1d0d006477c74bf863d0`
* Rounding probe SHA-256 `eae70bdee3de57343313872081c95b29bc3d6a66da1401a4b0cd8674ec4046b1`

These are development diagnostics, separate from the
[benchmark campaign](../benchmarks.md#workload-and-timing). Positive
gains indicate more tokens per second or fewer seconds. Each column
uses the baseline from its own pair.

### Short-prompt decode

We ran `scripts/timed_load.py` with code and prose, one and eight
clients, 128 greedy output tokens and two repetitions per class and
concurrency. The medians are aggregate engine decode tokens/s.
They cover decode steps only. With at most 43 input tokens plus 128
output tokens, these requests always fit the 512-entry budget. The
selector returns the IDs without ranking them.

| Class · clients | Base 1 | Edit 1 | Gain 1 | Base 2 | Edit 2 | Gain 2 |
|---|---:|---:|---:|---:|---:|---:|
| Code · 1 | 102.49 | 102.52 | +0.03% | 102.08 | 102.25 | +0.17% |
| Code · 8 | 261.67 | 262.56 | +0.34% | 260.11 | 261.69 | +0.61% |
| Prose · 1 | 72.69 | 72.46 | −0.33% | 72.11 | 72.53 | +0.59% |
| Prose · 8 | 208.82 | 209.75 | +0.45% | 208.38 | 209.52 | +0.55% |

### Cold prefill

We ran `scripts/serve_prefill_probe.py` with targets 512, 2,048,
8,192 and 32,768, three repetitions, no thinking and tag `g1214`.
These are median engine prefill seconds for one client with a
single output token.

| Actual tokens | Base 1 | Edit 1 | Gain 1 | Base 2 | Edit 2 | Gain 2 |
|---|---:|---:|---:|---:|---:|---:|
| 517–526 | 0.2984 | 0.2984 | 0.00% | 0.3003 | 0.2984 | +0.63% |
| 2,066–2,098 | 0.5684 | 0.5174 | +8.97% | 0.5184 | 0.5482 | −5.75% |
| 8,285–8,316 | 0.9954 | 0.9841 | +1.14% | 1.0085 | 1.0110 | −0.25% |
| 33,387–33,466 | 3.1545 | 3.0334 | +3.84% | 3.1772 | 3.1181 | +1.86% |

### Longer prompts

One client requested 128 greedy output tokens after each cold prompt.
We used contiguous 900-word slices of the GSM8K test questions, sampled
with Python seed 823 and truncated to the target length in words.
The three word counts were 26,425, 105,703 and 422,812.
Each case ran once per boot. Treat small differences cautiously.

**Engine decode tokens/s**

| Prompt tokens | Base 1 | Edit 1 | Gain 1 | Base 2 | Edit 2 | Gain 2 |
|---|---:|---:|---:|---:|---:|---:|
| 33,267 | 68.89 | 69.12 | +0.33% | 67.90 | 68.91 | +1.49% |
| 132,521 | 63.09 | 65.55 | +3.90% | 63.21 | 65.15 | +3.08% |
| 529,946 | 53.96 | 59.23 | +9.77% | 54.13 | 58.01 | +7.17% |

**Engine prefill seconds**

| Prompt tokens | Base 1 | Edit 1 | Gain 1 | Base 2 | Edit 2 | Gain 2 |
|---|---:|---:|---:|---:|---:|---:|
| 33,267 | 3.1368 | 3.0658 | +2.26% | 3.1586 | 3.1118 | +1.48% |
| 132,521 | 11.6554 | 11.5019 | +1.32% | 11.6989 | 11.6066 | +0.79% |
| 529,946 | 49.3817 | 49.0129 | +0.75% | 49.7110 | 49.1460 | +1.14% |

## How the kernels work

The candidate layer ranks complete blocks of eight entries by maximum
score. A partial tail is always eligible. At an exact boundary the newest
complete block is pinned. The layer retains up to 2,048 blocks. It and
the later restricted indexers select 512 entries from the pool.

* Each decode warp has 32 heads. Each lane now expands four bytes of
  each key into shared memory for all heads. Each head converts a query
  pair once for four independent dots. An E4M3 product needs at most
  eight significant bits. Nonzero finite products are between 2⁻¹⁸ and
  448² in magnitude, so an FP32 fused multiply-add preserves the original
  rounding for each dimension. The scale products, ReLU, head reduction
  and composite tie keys retain their order. The scoring grid now targets
  288 stripes across the batch. We also enumerated all 64,516 pairs of
  finite E4M3 codes and verified that rounding their products to FP32
  changed none of them.
* Prefill uses the same radix selection as decode, with the block key
  computed directly from the logits. It no longer repeatedly sorts and
  merges tiles. Even the maximum budget needs just 29,696 bytes of
  dynamic shared memory. No opt-in or cached device limit is required.
* If every entry fits, selection emits IDs directly. A short request can
  therefore see little benefit. These changes affect index selection,
  one part of attention. Expert traffic, collectives and Engram reads
  still contribute to the time per token.

## Selection timings

We compared separately linked Release objects on one GB10 (CUDA 13.0,
SM 121a, driver 580.173.02). Inputs were synthetic finite E4M3 values
from MT19937 seed 1024, signed weights, power-of-two scales, 64 entries
per physical block and a reversed block table. Within each case row
`r` sees `entries - r % 7` items. The comparison covered all written
keys, IDs, counts and untouched padding. The CUDA tests separately
checked every score bit against a host dot product on a smaller pool,
and compared the block ranking including ties against a host sort.

Each time is a median over nine CUDA-event observations per arm. Four
pairs alternated the launch order. The table shows percentage time saved
in the weakest pair for each targeted case. Entry counts give the length
before any restriction to the candidate pool.

| Selection | Query rows | 8,192 | 32,768 | 524,288 |
|---|---:|---:|---:|---:|
| Decode blocks | 3 | — | 30.72% | 49.01% |
| Decode blocks | 22 | — | 52.86% | 56.10% |
| Decode listed entries | 3 | 25.92% | 31.49% | — |
| Decode listed entries | 22 | 49.45% | 50.93% | — |
| Prefill blocks from existing logits | 129 | — | 70.60% | 56.66% |

All ten targets exceeded the 5% requirement. Ten other cases protected
short rows and nonaligned lengths, including 513, 16,392 and 131,073
entries. The smallest margin was three rows at 513 entries, essentially
unchanged at 0.10% less time in the weakest pair. All protected cases
stayed within the 3% regression limit. The prefill times above exclude
logit generation. The measurements cover these kernels on one GPU.

## Expert projection checks

In tiled decode, two byte permutations now look up four MXFP4
magnitudes at a time. We checked all 65,536 possible packed halfwords
against the E2M1 table, including both signs of zero. The multipliers
and the tensor-core accumulation order are unchanged. In tiled BF16
prefill, the routed down projection now reuses the shared expert's
exchange through the retired operand buffer. Eight consecutive BF16
outputs fit a 16-byte store. An unaligned destination uses scalar
stores. The CUDA test compares both paths with the original layout
and checks padding with an odd stride.

We linked the original and candidate objects into one driver and used
the same TP4 weight slice as in the rounding experiments. An initial
link merged the two weak launch functions for the down projection.
We discarded those measurements and verified distinct call targets
in the corrected binary. The serving executables were always separate.

| Operation | Rows | Median time saved | Worst pair |
|---|---:|---:|---:|
| Routed decode | 1 | 3.59% | 3.10% |
| Routed decode | 3 | 0.56% | 0.45% |
| Routed decode | 22 | 0.15% | 0.13% |
| Routed decode | 64 | 0.22% | −0.40% |
| Prefill gate, activation and down | 512 | 0.23% | 0.10% |
| Prefill gate, activation and down | 2,048 | 0.16% | 0.14% |
| Prefill gate, activation and down | 8,192 | 0.65% | 0.61% |
| Prefill gate, activation and down | 33,792 | 1.57% | 1.50% |

Each of four alternating pairs used 11 CUDA-event observations per
arm. All output buffers agreed byte for byte. These diagnostics
missed a 1% goal across 3 and 22 decode rows and 8,192 and 33,792
prefill rows. The weighting of these shapes depends on the workload.
The isolated down projection saved 3.7% at 33,792 rows in the
development sweep. Timing it alone overstates the effect on the
combined operation.

## Precision experiments on the routed experts

For each of 1, 3, 8, 9, 22 and 64 rows we used the checkpoint's layer 12
rank-zero weights, six distinct expert routes per row, and seeded normal
activations rounded to BF16. We compared 369,792 routed activations and
3,287,040 FP32 down-projection values with the unchanged engine. The
last column rounds those FP32 values to BF16 for comparison.

| Experiment | BF16 activations changed | FP32 outputs changed | Outputs differing at BF16 |
|---|---:|---:|---:|
| Four-weight byte permutation | 0 | 0 | 0 |
| Final FP64 sum in FP32 | 8 | 17,427 | 1,360 |
| FP32 sum and accumulating the second MMA in place | 10 | 143,201 | 1,380 |

Both reduced-precision trials changed some activations by two BF16 steps
(maximum absolute change 0.03125). The largest absolute output change
was 0.0029296875 and the largest per-shape relative L2 change was
0.000117419. On a fixed sample of 51,360 down-projection dots, the
baseline differed from a CPU FP64 calculation at BF16 precision once.
Each shortcut differed 22 times. That reference used the original BF16
activations, so the comparison includes propagation from the gate.
Neither shortcut was included in the serving binary. These counts
describe this layer and input distribution only. They do not estimate
the probability of a different generated token.

### Observing real expert inputs

A separate instrumented binary ran one 33,267-token prompt with 128
greedy output tokens on the four GB10s. We sampled every 17th main-model
six-route expert call in the decode position range, starting with the first.
The 144 sampled calls per rank covered 418 active rows, with batches of
two through five rows. The probe replayed the two arithmetic variants
on the same hidden rows and routes. It used separate scratch activations
and compared each variant with the original before the rank reduction.
The original values continued through the network. No speed measurements
from that build enter the timing comparison.

| Arithmetic | BF16 activations changed out of 5,778,432 | FP32 down values changed out of 51,363,840 | Different at BF16 | More than one BF16 step |
|---|---:|---:|---:|---:|
| FP32 final sum | 136 | 455,742 | 18,029 (0.03510%) | 3,214 |
| Also accumulate the second MMA in place | 139 | 1,948,267 | 18,252 (0.03553%) | 3,229 |

Each variant changed 16 activations by more than one BF16 step. The
peak absolute changes were 0.015625 at the activation and 0.0009765625
at the down projection. All observed values were finite. This probe
measures local propagation through one expert at a time. It cannot
measure a whole-model quality loss or a token disagreement rate for
either shortcut.
