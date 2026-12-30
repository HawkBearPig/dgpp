# DeepSeek-V4.1-Flash-1214 EXL3 2.8 bpw

Port plan, 2026-12-20. The target is the text, tool and three-stage DSpark path
of [Avifenesh's checkpoint](https://huggingface.co/Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw/tree/982bd4a31a1f1bab6176c9b9981d126b7b95acb8).
Use [DeepSeek 1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522)
for the reference forward, token map and Engram shards. The
[rank-block loader](https://github.com/avifenesh/drinkme/blob/81b99921c5c4a6fc129dd4104ff96f83fa7b2c50/recipes/deepseek-1214-spark/patches/01-rank-block.patch)
describes the changed tile order. The checkpoint includes the 1214 encoder with
`tokenize_prompt`. Reuse DGPP's [1214 prompt and generation contract](model_cards/DeepSeek-V4.1-Flash-1214.md),
including literal special tokens in user input. The original text deployment
skipped the vision tensors. Both templates now load the
[1214 vision tower](vision.md#deepseek-v41-flash-1214) from this pack.

## Weight contract

The 89 shard headers at the pinned revision contain 192,344 tensors (189.65 GiB
of payload). The index lists another 12 tensors in shards 47 and 48 of the
48-shard base model. Require those shards or the matching Engram source. Keep
the two FP8 embedding tables on disk, expand E8M0 scales exactly, and load the
other eight Engram tensors (FP8 projections with 32 by 32 scales and BF16 key
and query weights) using the release path. The 1017 and 1214 snapshots have
byte-identical model and tokenizer configs, with different Engram payloads.
Serving validates the 1214 source by its official repository ID or the
`tokenize_prompt` entry point in a mirror's `encoding/encoding.py`. The
resident image includes both source shards in its header key and payload
samples.

There are 47,855 EXL3 matrices. Reuse the [integer mul1 decoder](deepseek_v41_flash_exl3_plan.md)
with its 128-wide transforms and FP16 input and output scales. The 40 trunk
layers retain 384 experts each, 6 selected per token. Their 177.47 GiB of
routed tensors alone rule out single-node resident serving. Read the 2–5 bit
width per expert from `exl3_moe_plan.json`, using `k` for gate and up and
`k_down` when present for down. In 4,774 experts the down projection gets
an extra bit. Dispatch by each projection's width in decode and prefill.

Every routed gate and up trellis, including the draft's, stores two contiguous
blocks of shape [320,72,16 × bits] in input-major tile order. Map each global
output tile to its block and block-local column before retiling. Scales and
down-projection tiles follow ordinary EXL3 order. This also lets TP4 split
the 18 intermediate blocks as 5/5/4/4 or 4/4/5/5, with slices crossing the
stored block boundary. The other projections use ordinary three-axis tiles.

The trunk uses 5 bits for attention (including `wkv`, verified in the headers),
6 for the eight `wo_a` slices and the vocabulary head, and 5 for the shared
expert. The CSA2 indexer and compressor, routers and biases keep release
types. Draft layers 40–42 use 3-bit routed experts, 5-bit shared experts,
5-bit attention with FP8 `wo_a`, and 6-bit `main_proj`. The confidence and
Markov weights are BF16. Reuse the family verifier and scheduling options.

## Placement and validation

Every TP rank owns whole attention groups, slices of expert intermediate
channels, vocabulary rows and Engram hash heads. Replicate latent inputs,
routers, embedding and draft auxiliary heads. The loader's counting pass
uses the published plan, including all three draft stages. The initial
memory estimates below used a 4,096-token prefill budget and a shared
1,048,576-token KV pool. The head node ran `--memory-plan` for every rank.
Page records are shown separately. Each GB10 has approximately 121 GiB
visible to the OS.

| Nodes | Placement | Largest resident weights | Single-worker staging | Slots | Serving plan + page records |
|---:|---|---:|---:|---:|---|
| 1 | Entire checkpoint | 188.96 GiB | 5.40 GiB | — | Exceeds physical memory even without DSpark (183.70 GiB) |
| 2 | 4 groups, 1,152 intermediate channels | 95.68 GiB | 2.71 GiB | 4 | 101.16 + 1.37 GiB |
| 4 | 2 groups, 512 or 640 intermediate channels | 49.04 GiB | 1.37 GiB | 16 | 67.69 + 0.91 GiB |

TP2 has equal weights on both ranks. TP4 ranks 2 and 3 carry 49.0439 GiB
each, versus 49.0390 GiB on ranks 0 and 1. Without DSpark the tightest
ranks carry 92.94 GiB at TP2 and 47.57 GiB at TP4. Load staging is transient
and is released before serving caches are allocated.

The two-node template now allows 8,192 prefill tokens per tick. Its
revised plan uses 103.34 GiB plus 1.40 GiB of page records per rank.
The four-node template retains the original prefill budget.

The two-node schedule allows up to seven DSpark proposals. Each
request can verify a different number. The scheduler uses a cost
estimate of 31.1 ms plus 3.45 ms per row for batches. The four-node
template allows up to five proposals. Both use the full 6-bit
vocabulary head for drafting and target verification.

For one greedy request on two nodes, the scheduler combines DSpark's
confidence with the difference between the two highest draft logits
to choose how many proposals to verify. On a pass that verifies
`k` proposals, the scalar graph generates up to `min(7, k + 2)`
proposals for the following pass. This leaves room to increase depth
again. A batch still drafts the full block for each slot and schedules
verification per request. The target always has the final say on
which tokens to commit.

Validate config and plan failures, the exact tensor census, TP slicing,
mixed-width kernels and the serialized fixture before live checks. For
available worlds check cold and warm images, greedy target and draft parity,
chunked prefill and request isolation. Record measured memory and timing
only for runs that meet the [benchmark protocol](benchmarks.md#workload-and-timing).

## Keeping the target calculation intact on two Sparks

All six routed experts and the shared expert contribute to each token.
A heavily used expert can receive nearly the entire prompt. Sizing every
expert's work by that maximum wastes most of the GPU launches. During
prefill the GPU divides nonempty segments into tiles of at most 64 rows.
For the TP2 mixed pack at 8,192 tokens or more per chunk, the mean
number of routed rows per expert reaches 128. The segmenter and all
three grouped projections then use 128-row tiles. The dispatch uses the
current chunk size, including for the short tail of a long request.
On a TP2 rank-blocked model with an 8K prefill buffer the constructor
sets the shared-memory attributes for the wide mixed and shared kernels
before the first request.

For TP2 device batches of at least 128 tokens the input rotation reads
tokens in order and uses the inverse slot map to write each expert's
gate and up inputs. The shared expert has its own contiguous rows.
Each warp applies clamped SwiGLU and the down input rotation to 128
columns, retaining both BF16 roundings in registers. The down output
stays FP32. The final vectorized sum folds six routes in expert order
with stable ties, then adds the shared contribution and rounds to BF16.
The debug dump path still materializes the intermediate activation.

The dense projections keep the same FP32 split sums during prefill.
When there are enough output tiles, a block can compute and combine
those sums in registers. Staged TP2 attention uses a single compensated
pass. When both sources fit in staging, the same kernel combines them
and writes the BF16 result directly for the EXL3 projections.
The live window holds the aligned prefix and its final short suffix
together. The serialized prefix format is unchanged.

For up to 32 decode rows the four independent `wo_a` projections share
a launch. Each keeps its own rotations, scales and reduction order.
The four-group kernel and the TP2 5-bit attention projections stage
three windows at up to 16 rows and two windows at 17–32 rows.
Four groups of 32 rows exactly fill the existing 128-row split scratch.
Larger inputs use separate projections. These choices reduce the shared memory per block on GB10
while preserving the split boundaries and the FP32 accumulation order.
Grouped attention handles two sets of 16 heads per rank and retains
the original group order. The CUDA tests compare both paths byte for
byte with the separate projections and general attention implementation.

## Precision of the expert sum on two Sparks

A diagnostic build of `6cb484e0` (server SHA-256
`1b2b743e4a9e7e53c9ca9a57182db0de07356d53dca4fcae36f9e2b9c7ad0ec9`)
tested rounding the routed and shared down outputs before their
ordered FP32 sum. On 21,299,200 sampled rank-local values, recomputing
the original sum reproduced every BF16 result. Rounding the inputs to
BF16 changed 8,003,813 results. Rounding them to FP16 changed 1,735,888.

For a separate check with prefix reuse disabled, each precision ran
through the remaining layers with fresh routing decisions. The inputs
were 12 GSM8K excerpts and 12 HumanEval excerpts, each in a single
prefill. For each of the last 32 positions the two ranks supplied
all 129,280 logits before sampling. Repeating four FP32 inputs
reproduced every logit byte for all 128 control positions.

| Down output before the sum | Changed argmax out of 768 | Mean KL from FP32 (nats) | 99th percentile KL | Changed one-token replies out of 24 |
|---|---:|---:|---:|---:|
| BF16 | 25 | 0.015783 | 0.300656 | 3 |
| FP16 | 24 | 0.014122 | 0.227193 | 2 |

The reference is the same EXL3 checkpoint with FP32 down outputs.
These counts measure changes in predictions. They do not estimate
task accuracy or differences from the original unquantized model.
Both alternatives affected replies, so the served path keeps FP32.

## Host checks, 2026-12-20

The pinned headers and 1214 companion matched all 192,356 tensors, including
13 FP8 matrices and 266 skipped vision tensors. For real layer 2 weights,
check one expert of each parity for each of the seven observed gate/up and
down width pairs. Reconstruct the ordinary trellis by concatenating each
input tile row's two output halves, then slice and retile it independently.
All 252 gate, up and down slices across TP2 and TP4 matched the loader,
including the input and output scales and 28 TP4 slices that straddle
the stored boundary. The tiny fixture includes both absolute draft indices
and a separate indexed Engram source for loader tests. The NumPy reference
decodes each output half separately before concatenating its channels.

## GPU and serving checks, 2026-12-20

The release build used source `42236d8a` with the port applied and server
SHA-256 `20da27847af81d5fd498df39beed83448907e0c772085e3da34e1d8deba2ed33`.
All 59 selected CTest cases passed. These included the original and EXL3
DeepSeek fixtures, the Qwen loader and the shared MoE kernels. The 15
Avifenesh cases covered end-to-end and teacher-forced forwards against
NumPy, bounded prefill, Engram, tensor parallelism, graph replay and
DSpark. The [model card](model_cards/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw.md#validation-on-dgx-spark)
records the live checks and the code prompt's output limit. Both node
counts built resident images on first load and reused all 43 layers on
the next startup.

The first two-node optimization checks used the same revision with local
changes and server SHA-256
`423ea5bd5bbc44e9ad4e0dd6f51458897a3df15dcfa204b614f572de3e073079`.
All 21 selected GPU tests and 33 additional regression checks passed.
Both serving ranks ran the same binary, had zero process swap at the
start and end, and recorded matching operation streams. The four cold
prompts reported zero cached tokens. The first tokens, the five greedy
workloads and two additional prompts for storage engines and Python code
matched the original binary. The mixed two- and four-client replies
also matched. In a separate check, 16 uncached completion prompts
produced identical first choices and top-five log probabilities over
128 positions. This compares the values returned by the API. It does
not measure full-vocabulary KL divergence.

For the two-Spark comparison we used the
[public prompts and token budgets](https://github.com/npushkarev/dsv41-1214-dgx-spark-toolkit/blob/c23f5d1c481334acc8646a6a8cf89f62fd41413d/benchmarks/perf_intel_bench.py)
from the [TensorFold report](https://forums.developer.nvidia.com/t/deepseek-v4-1-flash-1214-on-2x-dgx-spark-cx7-rocev2-120-5-tok-s-code-216-8-tok-s-copy-edit-3-182-tok-s-prefill-1m-ctx-2-1-gib-kdump-fix/392654/6).
That report uses a different checkpoint, a router cutoff of 0.85 and
stream timing. DGPP retains every selected expert. Subsequent performance
comparisons use the [unpruned TensorFold 1214 run](https://github.com/sudoingX/dgx-spark-deepseek-v41/blob/a66a7f291097df7f44828911c67dd4d8d3c4c5ae/BENCHMARKS.md)
and its [client](https://github.com/bertholomus/TensorFold/blob/fe6f9f7b/tools/dsv41/kit_bench.py).
It uses Mia-AiLab's 2.9 bpw weights. Its first-to-last streamed token
timings are a separate diagnostic from the DGPP engine counters.
The counting prompt is excluded from the choice of draft schedule.

## Two-Spark numerical check

The TP2 rank-blocked pack uses a single pass over the main attention
cache during staged prefill. BF16 tensor core products include a second
term for the residual left by rounding each softmax weight to BF16.
The fused kernel combines the main cache with the sliding window and
sink, applies inverse RoPE and stores the BF16 heads for the EXL3 output
projection. The checkpoint, cache formats, number of selected experts
and target verification rules are unchanged. This changes floating-point
rounding before the first generated token. Exact replay across these
two server builds is not guaranteed.

The CUDA test `dsa_compensated_prefill_matches_fp64` checks normalized
main attention against double precision on the same decoded keys at
16 and 32 local heads. Its relative RMS error limit is 0.00002.
`csa2_unsplit_prefill_matches_staged_sources_and_finish` checks the
fused output bit for bit against the separate compensated and finish
kernels, including empty lists, padding and staging overflow.

For the live comparison, both ranks used the same Avifenesh weights and
identical input tokens. A diagnostic build collected the last 32 logit
vectors of each input before sampling. It ran the original four-way
reduction, the compensated single pass and a reference that computed
main-cache dot products, softmax and value sums in FP64. The reference
returned FP32 partials to the usual window and sink calculation. Later
layers ran normally, including fresh routing decisions. The two vocabulary
shards were concatenated before normalization. KL is in nats, from this
reference to the path being evaluated. This measures the effect of
attention arithmetic within the quantized model. It cannot establish
the checkpoint's error relative to native DeepSeek weights.

The comparison used source `42236d8a` with local changes and
diagnostic binary SHA-256
`61b385f476de3c2ceccf33059885b783085da81cbe2f813f769277031e328ac7`.
Both two-rank runs had matching operation streams and zero process
swap before and after. Prefix caching was disabled. The first run used
40 excerpts from GSM8K and HumanEval. The second used the 16 original
completion probes and 24 repository excerpts. Context lengths were
79–2,363 tokens. In each excerpt the first 31 scored rows also had a
known next token. These inputs measure next-token behavior, not solved
tasks or general reasoning ability.

| Paired diagnostic | Four partials | Compensated single pass |
|---|---:|---:|
| Top choice agrees with FP64 attention, out of 2,560 | 2,504 | 2,508 |
| Mean KL from FP64 attention, nats | 0.005809 | 0.005471 |
| Known next token predicted correctly, out of 2,480 | 1,965 | 1,964 |
| Mean next-token loss, nats | 0.94191 | 0.94079 |

Paired bootstrap intervals resample whole excerpts within each run
(10,000 draws). The 95% intervals for the change were −0.00099 to
+0.00028 nats for KL and −0.00719 to +0.00515 nats for next-token loss.
The two paths agreed on 2,513 of 2,560 top choices. Even a small
rounding change upstream can change the winning token after many layers.
In the original eight-token completions, five of 16 diverged. At the
first difference, the reference preferred each path twice and picked a
third token once. The common prefix matched the reference in all five.
The sample is consistent with a small numerical change in either direction.

## Adaptive proposal width on two Sparks

The two-Spark control already varied the number of verified drafts.
For the same seven-position limit, the new scalar policy also varies
the next proposal width. A separate control used five positions.
All three schedules returned identical text, finish reasons and token
counts on 20 distinct single-client prompts and 12 replies from mixed
two- and four-client requests. Adaptive width reduced the number of
single-client passes from 1,799 to 1,765 for 5,612 decode tokens at
the same seven-position limit. It helped on 13 of 20 prompts. The
benefit depended on the prompt mix.

The adaptive proposal campaign used source `42236d8a` with local changes
and server SHA-256
`822b1467f11c818dfe84e5a409cbf34c8d60af13237a191c4ac389fdc7bdb13f`.
It ran the serving, prefill, API, transcript and plain phases. The
60 decode measurements passed the output checks at the standard
256-token budget. All 12 cold probes had zero cached tokens. All nine
API checks passed, and isolation preserved the reply. For each of five
classes, the three adaptive replies and three plain replies matched.
Both launches had matching operation streams and zero process swap
on both ranks before and after measurement.

## Two-Spark Engram prefill

Each node looks up twelve rows per token in each of two local files.
Even a short prompt can touch thousands of widely separated pages.
Layer 1 needs its rows almost immediately. Layer 14 can overlap the
second gather with the intervening computation.

For chunks of at least 512 tokens, the two-Spark loader groups rows by
4 KiB file page. It reads each missing page once per gather through
bounded Linux AIO queues and copies the original 256 code bytes and
eight scale bytes into token order. The scale reader checks page
residency while payload reads are in flight. This lets it reuse scales
retained by `ngram_cache_keep_mib` without pinning memory. Payload
reads bypass the page cache, so a repeated uncached prompt can cost
additional NVMe reads. No weights, token IDs or arithmetic change.

The loader uses the existing read-only mapping for smaller chunks,
decode, original checkpoint shards and filesystems without direct I/O.
If a queue fails, the loader drains outstanding work and repeats the
entire gather from the mapping. The loader test compares the resulting
bytes across disjoint row ranges, repeated IDs and a short final page.

For the external comparison, use the [unpruned TensorFold sample](https://github.com/sudoingX/dgx-spark-deepseek-v41/blob/a66a7f291097df7f44828911c67dd4d8d3c4c5ae/data/speed/samebox_1214/prefill_tf_exact.json)
and measure time to the first nonempty streamed token. Follow the
[client's prefill generator](https://github.com/bertholomus/TensorFold/blob/fe6f9f7b/tools/dsv41/kit_bench.py)
at exactly 2,048, 8,192 and 32,768 tokens. Request one greedy token
from `/v1/completions`. DGPP accepts text here, so round-trip each
prompt through the tokenizer and check the server's computed count
and zero cached tokens. The published run used time-derived seeds
and a different quant. For comparisons across DGPP builds use
`serve_campaign.py` with the same `--probe-tag` on fresh boots.
Its cold prefill numbers measure engine time. The target lengths
are approximate and an 8K probe can cross the 8,192-token boundary.

The 2026-12-20 two-Spark verification used source `42236d8a` with
local changes and server SHA-256
`ad56b61f78081c23ce80fb61d955afbc387ac6c7809e258824833ebf465cd269`.
All 16 selected tests passed. The byte comparison also passed with
failures injected separately into `io_setup`, `mincore`, `io_submit`
and `io_getevents`. The serving, prefill, API, transcript and plain
phases used the same template and prefill tag as the adaptive proposal
campaign. All 225 serving replies and all 12 cold first tokens matched
that build. Every cold probe computed the full prompt. Both launches
had matching operation streams and zero process swap on both ranks
before and after measurement.

In a separate pair of runs, 56 uncached completions returned identical
top choices and top-five log probabilities across all 168 scored
positions. Prompts at least 512 tokens long accounted for 109 of these
positions. A 50,492-token retrieval prompt returned the expected key.
