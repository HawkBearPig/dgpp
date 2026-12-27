# Hy4.1 Flash text interface

## 2026-12-24 plan

Use Tencent's [pinned checkpoint](https://huggingface.co/tencent/Hy4.1-flash/tree/0db369642c550cab91645d0c4a6bc1739da2ac0c)
for both the tokenizer and template. The three Isolated splits match DGPP's
DeepSeek V4.1 scanner. The released ByteLevel BPE has 120,000 base entries,
119,744 merges and 832 added tokens. The normalizer sequence is empty.
Compare full UTF-8 prompt bytes and token IDs with sandboxed Jinja and
Hugging Face tokenizers. Cover Chinese, kana, mixed scripts, whitespace,
history, consecutive tool results and both reasoning modes.

Interpret the checkpoint template directly. It formats token names by
substituting a single string into an empty placeholder. Keep named fields,
format specifiers and attribute access outside that operation. The default
effort is `high`. The template writes `<think:opensource>` at the end of
the generation prompt and closes it immediately for `no_think`. Check
reasoning transitions, the `preserved_thinking` kwarg and refusal of
unsupported effort levels.

The inner call format matches DGPP's existing typed argument parser.
An outer pair of `tool_calls:opensource` tokens brackets one or more calls.
Require the entire group to close before returning structured calls. Preserve
malformed or incomplete groups as literal text. Exercise the constrained
grammar with both single and parallel calls, JSON alternatives, required and
forbidden choices, and check that the real tokenizer, prompt builder and
parser agree on the same controls.

Both the Chat Completions and Responses APIs accept directly callable
tools. Hy4.1's template hides deferred definitions and expects a later
tool search result to supply them. DGPP cannot resolve those definitions
during decoding. Sending `defer_loading: true` returns HTTP 400 before
rendering so clients see the unsupported option and the grammar never
offers a hidden function. Omit the field or use `false`.

## 2026-12-24 image plan

Use the same pinned checkpoint's processor and the
[Transformers reference](https://github.com/huggingface/transformers/tree/aac86b4686cb8d29465a21ff9fb40c3c08b82098/src/transformers/models/hy_v4_vl).
Match its nearest-even resize, 4,096–4,194,304 pixel budgets, 16-pixel RGB
patches and 2×2 merge. Each 32-pixel row ends with one extra learned
embedding. Include it in the pad count and spatial offsets. Verify tiny,
rectangular, maximum-size and over-budget inputs, check template expansion
against the real tokenizer, and reject video requests in builds without FFmpeg.

Verify the 441 BF16 `vit.` names and shapes against shard headers. Replicate
the tower per rank. Reuse the existing cuBLASLt and vision kernels for
affine LayerNorm, attention and exact GELU. Pack Q, K and V together and
tile the queries to bound the score scratch at 16,384 patches. Preserve the
reference's offset bilinear grid, row-major patch ordering, channel-first
2×2 projection, pre-merge RMS rounding and per-row newline. Check these
features against independent host calculations, including a chunk that
starts on a newline. Keep the last encoded image across prefill chunks.
Compare dimensions and all RGB bytes before reusing embeddings.

The query tile holds up to 2,097,152 scores per head. At 1,024 patches
a single tile should reduce launch count and repeated reads compared with
eight fixed 128-query tiles. At 1,536 patches the larger tile has a short
tail. Compare the two schedules with identical packed synthetic weights,
pixels, cuBLASLt plan selection and workspace. Check all output bytes and
time warm encodes, forcing a pixel change before each call. Reject a
schedule if it changes results or raises the median encode cost beyond
run-to-run variation.

At 1,536 patches Nsight Systems attributed 31.6% of tower kernel time to
the 4,304-wide FFN down projection. cuBLASLt chose a small 16×16 WMMA
kernel at that width. Test zero-padding only this inner dimension to 4,352,
fusing activation padding with GELU and staging the weight through the
idle score storage. Require byte-identical sparse and dense test outputs
and a reproducible reduction in warm encode time including the copy.

The same trace put 18.3% in softmax. For rows up to 2,048 patches,
cache each lane's scores and exponentials in registers to avoid two
score reads and a second exponential. Keep the original warp reduction
and BF16 conversion. Check all output bytes, register spills and warm
latency at 256, 816, 1,024, 1,536 and 2,048 patches. Retain a dispatch
only where its time falls by more than measurement noise.

Padding retained the same small WMMA kernel. Test a bias-free FP32
down projection with bias and BF16 rounding fused into the residual
addition. This removes the constraint of the cuBLASLt bias epilogue.
Keep the checkpoint width and require byte-identical outputs against
the control, including a dense random down matrix.

## 2026-12-24 DFly 2.1 plan

Use the checkpoint's 5-layer draft with the
[vLLM fusion and correction sequence](https://github.com/vllm-project/vllm/blob/0e21a53a846a65fb2a1bf40cef64fd314ea74e7a/vllm/models/hy_v4/common/dfly_speculator.py)
and [SGLang's draft head precision](https://github.com/sgl-project/sglang/blob/fcde9ef1921cc97766d78ec0750712a6bb995dc8/python/sglang/srt/models/hunyuan_v4_dfly.py).
The accepted target row is its final normalized head input. Gather it
from the paged prefix at the position before the anchor. Fuse that row
with the anchor embedding and apply the three learned gates to slots
0–2. The remaining inputs are mask embeddings. Use causal attention with
the accepted target groups and latent KV. Fold each output projection
before its norm. The draft omits iHC, MoE and the target FFN output norm.

Compute the shared sharded LM projection once for all draft rows. Each
slot's correction takes the previous winning token, starting with the
anchor. Normalize and concatenate the draft hidden row and that token's
embedding, run SwiGLU and a rank-128 projection and apply the slot scale.
Add the projected correction before choosing a winner in canonical order.
Publish the confidence logit from the same hidden and scaled low-rank
row. The shared verification policy applies the sigmoid once and
uses the product of conditional probabilities for prefix survival.
A probability passed as a logit would constrain each estimate to
between 0.5 and 0.731. Exchange
one local winner per rank and request. The target retains sole authority
over verification and sampling.

Check against a host calculation at reduced dimensions, including active
and padded slots, nontrivial request mappings, page boundaries, multiple
depths and ties. Verify that no draft call mutates target cache contents.
Test eager and graph runs with changed anchors and bonus tokens. Compare
the full draft's accepted suffix and correction work before considering
any shortened or screened alternative.

On the synthetic 4-way shard with 3 proposals and 1 request, the
uncorrected head streamed at about 247 GB/s in a CUDA trace. The scan
after correction took a median 16.9 μs per slot while using only a single
block. Compare one block per 2,048 logits and a compact one-warp finish
against that scan. Require exact winners and scores on ties, no slowdown
of the full draft and a clear drop in kernel time. Group gate and up
projections with the target's packed pair launcher to remove a launch
per draft layer and correction.

The 2-bit draft head reads one sixth of the packed head's bytes before
rescoring. Compare its 32-block cap and exact rescore with the full BF16
head on a 30,208 × 3,072 shard. Check the three-row and 24-row launches
separately. A correction can promote a token outside all shortlisted
blocks. Construct a case where that happens and retain the full head
for exact DFly selection if the corrected winner is lost.

## Text and processor checks

The [prompt corpus](../tests/data/hy41_prompt_goldens.jsonl) has nine cases.
All rendered bytes and token IDs matched the pinned template and tokenizer.
The same assistant turn round-tripped through the constrained grammar
and incremental parser with two typed tool calls, including nested data
and a numeric-looking string. Tests also cover incomplete groups, the
order of tool responses, reasoning retention, malformed video requests and image
spans. A further 1,500 mixed-script user prompts matched Hugging Face
token IDs, including combining characters, emoji sequences, rare code
points and whitespace. The template supports image numbering. HTTP
requests use its default unnumbered form.

The CPU processor reproduced the reference dimensions, newline counts
and every resized RGB byte on 21 canvases from 1 × 1 through 3,840 × 2,160,
including 1 × 200, 2,048 × 2,048 and 2,500 × 2,500. The reference used
the pinned processor's smart resize and PyTorch 2.15.0 CPU antialiased
uint8 bicubic interpolation. Each axis uses its own fixed-point precision
and rounds back to bytes before the next pass.

## Native video

Tencent BF16 and RadixArk NVFP4 ship byte-identical tokenizer and
processor configurations. DGPP uses the sampling function from the pinned
[HYV4VL video processor](https://github.com/huggingface/transformers/blob/aac86b4686cb8d29465a21ff9fb40c3c08b82098/src/transformers/models/hy_v4_vl/video_processing_hy_v4_vl.py).
For inline videos the service explicitly enables sampling, using the
checkpoint's 2 fps unless the caller supplies `video_url.fps`. It counts
decoded frames, then converts and resizes only the selected frames.
The processor aligns both sides to the 32-pixel grid and limits each
frame to 1,048,576 pixels. The clip budget includes the newline column.
See [request limits](vision.md#hy41-flash) for the full calculation.

The [Flash processor](https://github.com/huggingface/transformers/blob/aac86b4686cb8d29465a21ff9fb40c3c08b82098/src/transformers/models/hy_v4_flash/processing_hy_v4_flash.py)
expands one pad per clip. Jinja renders the start, pad and end IDs
120122, 120124 and 120123 once. The frontend repeats the pad for every
projected cell and newline in frame order. The
[model](https://github.com/huggingface/transformers/blob/aac86b4686cb8d29465a21ff9fb40c3c08b82098/src/transformers/models/hy_v4_flash/modeling_hy_v4_flash.py)
uses a temporal patch of one, with no temporal or spatial video
compression. Each frame is a separate vision attention sequence. One
`ImageInput` per frame carries a single frame offset in the existing
video journal entry. This preserves frame identity on peers and bounds
the tower workspace to a single image.

For a merged grid with height `H` and width `W`, let `b` be the first
visual position and `f` the zero-based frame number. Its temporal
coordinate is `t = b + f × max(H, W + 1)`. A cell at row `r`, column
`c` has coordinates `(t, t + r, t + c)`, including `c = W` for each
newline. The end delimiter resumes text at the next block. The same
paged coordinate state survives a prefill cut in the middle of a row.

The native processor matched the reference grid, token counts and all
20,431,872 RGB bytes in 66 resize cases, including 1 × 1 and 3,840 × 2,160
sources and sample counts through 2,048. The reference used the pinned
resize function and PyTorch 2.15 CPU antialiased uint8 Lanczos, the
video configuration's resampling mode. The mixed prompt test uses
lossless MP4 and WebM fixtures with a still image between the clips.
It checks every ID against the checkpoint tokenizer and verifies that
the five-frame sample of ten source frames selects 0, 2, 4, 7 and 9.

We also compared the native GPU coordinates with the pinned model's
`get_vision_position_ids` across 79 cases. The test shuffled physical
pages and split frames into fragments of 1–114 tokens. It included the
surrounding text and clips up to 2,048 frames. All three coordinates
matched at each of 2,694,589 positions. The CUDA regression test covers
a three-frame clip with a cut inside its second frame.

Run the live checks from the repository on an idle Hy4.1 deployment.
The client uses FFmpeg with libx264rgb and libvpx-vp9 to build the clips.

```bash
python3 scripts/minimax_video_api_check.py --url http://127.0.0.1:18080 \
  --output benchmarks/results/hy41-video-check.json
```

Pass `--clip-limits` to add two independent boundary cases. Sixty
1,248 × 800 frames require exactly 60,000 visual tokens. A 2,050-frame
source at 32 × 32 exercises the sample cap, with two visual tokens per
retained frame. The test subtracts the common question and delimiter
count before checking both totals.

### Distributed checks

The functional checks on 2026-12-27 used the working tree based on
`c50f93082a34bd4072358d8bce0f23c11fdf00c3` and a Release server with SHA-256
`248ef29a1b19b8ea3e72650907ccc538ade6854e6fb05fe4260c573ed49f6a90`.
All deployments used scheduled DFly with up to three proposals. The
four-node FP8 run overrode the NVFP4 template's KV format and verified
native FP8 prefill and decode attention in the startup log.

The cache probe asked for the final color of an eight-frame clip,
replayed it, then changed the last four frames. The system message
included a per-run identifier, so the text length varied slightly.

| Checkpoint | Nodes | KV and attention | Prompt tokens | Reused on replay | Reused after change |
| --- | ---: | --- | ---: | ---: | ---: |
| RadixArk NVFP4 | 1 | BF16 | 10,942 | 10,941 | 2,478 |
| RadixArk NVFP4 | 2 | BF16 | 10,939 | 10,938 | 2,475 |
| RadixArk NVFP4 | 4 | BF16 | 10,938 | 10,937 | 2,474 |
| RadixArk NVFP4 | 4 | FP8 | 10,937 | 10,936 | 2,473 |
| Tencent BF16 | 4 | BF16 | 10,941 | 10,940 | 2,477 |

Cold and cache-disabled requests reported zero reused tokens. Changing
the clip changed the answer from blue to green in every run. Returning
to the original clip in a streaming follow-up recovered the original
answer and the full replay prefix. Every rank ran the same binary with
zero process swap, and operation streams matched within each deployment.

Each deployment processed ordered color changes, two clips in one
prompt, mixed image and video, one-frame and odd-length clips, a
9,125-token prompt crossing the 8,192-token prefill boundary, and a
blue square moving left and right. At 2 fps each motion clip produced
514 prompt tokens. At 1 fps it produced 280, exactly three fewer
78-token frames. Required function calls and strict JSON output both
identified the first and last colors. The four-node checks also used
lossy 4:2:0 H.264 and VP9 clips with silent audio tracks.

In the large-clip check, 60 frames at 1,248 × 800 produced 60,052 prompt
tokens including 52 tokens of text and delimiters. Both Tencent BF16 and
RadixArk with FP8 KV returned the correct color order. The FP8 run also
processed 2,050 source frames at 32 × 32 and reported 4,148 prompt tokens,
consistent with 2,048 retained frames. These tests exercise the two
limits separately.

Large clips can delay the first collective. The 60-frame input carried
179,712,000 RGB bytes before base64 encoding. The journal writer sends
the complete record to each peer in sequence. In the FP8 run, prefill
start times spanned 545 ms across the ranks. Two ranks reported waiting
502 and 505 ms on the same collective. All four completed the request.
The timestamps alone do not separate journal transfer, parsing and local
encoder time.

## Vision tower experiments

All 441 vision tensor names, dimensions and dtypes match the checkpoint
headers. Each rank holds 933,258,720 BF16 weight bytes before alignment.
The tower reuses a 380 MiB device allocation for the full range of image
sizes. The cached RGB identity occupies at most 12 MiB on the host.
The [host oracle](../tests/cuda/hy41_vision_test.cpp) checks full-width
projections, a nonzero transformer layer, 26 identity layers, 2×2 merging
and embedding placement. It also reshapes and changes cached pixels.
The largest RMS error against the oracle was 0.000012 and the maximum
absolute error was 0.00390625. Text rows, newline rows and copies were
exact. Compute Sanitizer reported zero memory errors.

These are isolated GB10 CUDA event medians over five warm encodes on
synthetic weights. The active down matrix was dense. Each call changed
one pixel to force recomputation. The control used 128-query tiles,
the existing vision softmax and a cuBLASLt bias epilogue. All final
output bytes matched the control at the sizes below.

| Pixels | Patches | Control ms | Selected path ms |
|---|---:|---:|---:|
| 256 × 384 | 384 | 16.72 | 11.26 |
| 512 × 512 | 1,024 | 54.57 | 36.49 |
| 1,024 × 384 | 1,536 | 94.71 | 65.32 |
| 1,024 × 512 | 2,048 | 120.76 | 112.59 |
| 1,056 × 512 | 2,112 | 138.69 | 142.13 |
| 1,024 × 960 | 3,840 | 482.48 | 489.93 |
| 1,024 × 1,024 | 4,096 | 493.58 | 488.04 |

Keep each softmax row in warp registers at 384–2,048 patches. The two
specializations use up to 32 or 64 scores per lane without spills. At
384–2,047 patches, write the FP32 down projection without a bias epilogue,
then apply bias, round to BF16 and add the residual in one pass. The
24-patch dense test changed bytes under this transformation, so small
images keep the original epilogue. Padding the inner dimension to 4,352
kept the small WMMA kernel and raised the 1,536-patch median from 94.70
to 96.22 ms including staging.

The widest possible query tile regressed 816–1,536 patches by 9–14%.
At 2,112 patches the cost rose from 145 to 165 ms. A 128-query tile
at 2,048 patches needs 24 MiB for scores and probabilities, matching
GB10's L2. The selected path keeps 128 queries below 4,096 patches.
The 2,112- and 3,840-patch rows exercise that same control path and show
up to 2.5% run variation. At 4,096 patches the scores alone exceed L2.
Larger tiles there saved about 1% across two experiments. These timings
exclude text prefill, distributed execution and the first cuBLASLt setup.

## DFly selection and cost

The [reduced-dimension oracle](../tests/cuda/hy41_dfly_test.cpp) verified
proposals and confidence for depths 1, 3 and 7 in eager mode and graph
replay. Replays changed request order, active slots, page boundaries
and bonus IDs. The test included a 30,208-row vocabulary slice, ties
and corrections that moved the winner to the last 128 rows. The paged
hidden vectors, KV, group selections and tables stayed byte-identical.
An independent four-rank sum of the staged winner records reproduced
global IDs and scores. Compute Sanitizer reported zero memory errors.

To isolate compute, a single GB10 ran the five-layer BF16 draft with
four-way rank-0 shapes, synthetic zero weights and local staging in
place of network reductions. At depth 3 with one request and 64 cached
tokens, a graph replay took 4.16 ms in the initial 20-run control.
About 902 MB of projection reads per pass correspond to 217 GB/s.
Nsight Systems attributed 86% of kernel time to projection kernels.
The full correction scan took a median 16.93 μs per slot. Splitting
the shard into 15 blocks reduced this to 4.67 μs plus 1.28 μs for a
one-warp finish. In alternating 30-run groups the control and split
versions averaged 4.21 and 4.16 ms per replay at one request, 4.27
and 4.24 ms at four and 4.62 and 4.61 ms at eight. The small full-pass
differences overlap run variation. The kernel comparison isolates the
benefit of splitting the scan.

At 4,096 cached tokens the selected path gave these median times over
30 repetitions. Each row includes the full draft and sequential
correction. It excludes the target verifier and inter-rank waits.

| Requests | Proposals | Graph ms | Eager ms |
|---:|---:|---:|---:|
| 1 | 1 | 3.45 | 3.67 |
| 1 | 3 | 4.26 | 4.53 |
| 1 | 7 | 5.93 | 6.36 |
| 8 | 1 | 3.93 | 4.19 |
| 8 | 3 | 5.20 | 5.52 |
| 8 | 7 | 7.76 | 8.25 |

The hidden half of the correction's gate and up products is independent
of the previous winner. Reusing it with packed weights could save
28.3 MB per extra slot, about 0.28 ms at depth 3 or 0.83 ms at depth 7
at 204 GB/s. This upper estimate assumes free storage and restart of
the exact FP32 MMA accumulator. Adding two partial products after
independent reductions would change rounding. The shared MMA kernel
has no continuation API, so retain the full chain until an integrated
profile shows enough time at this site.

The isolated 2-bit screen and exact rescore used a 32-block cap, a
synthetic dense BF16 head and 50 calls in each alternating group.
At 3 rows the median fell from 799 to 445 μs. At 24 rows it rose from
794 to 2,121 μs. After forcing a winning correction on the final token,
the shortlist lost that token on all 3 and all 24 rows. This deliberately
adverse example tests the ordering constraint. It says nothing about
acceptance on ordinary prompts. The exact DFly path applies correction
across all vocabulary rows before selecting a winner. An approximate
mode would need a separate target acceptance and elapsed-time comparison.

## Untruncated sampling

In a synthetic four-rank run with a 120,832-token head, depth 3 and
eight slots, all 162 stochastic decode steps took the exact gather
fallback. The latency slot held 84 global candidates at this depth.
The 83 candidates that fit the plain graph provide similar coverage
on a flat distribution. Requesting a wider table alone cannot enlarge
the slot. These synthetic rows do not predict the rate on trained
weights.

The host fallback widens through 1,024, 8,192 and 65,536 candidates
before trying the full list. Test whether reusing a single stable
radix order after a miss at 1,024 saves at least 25% on diffuse rows
versus repeated heap selection and comparison sorting. Run both the
plain and deterministic draft decisions with temperature 0.9, top-p
1 and no top-k or min-p truncation. Keep the same first prefix for
concentrated rows. Reject a change that slows those rows beyond run
variation or changes ordering, prefix mass, RNG consumption, returned
IDs, acceptance or reported log probabilities on any fixture.

### Host decision time

One GB10 CPU core ran 41 paired trials per case in randomized order
after one warm-up pair, using GCC 13.3 with `-O3 -ffp-contract=off`.
Each pair received the same adjusted logits, four-slice normalizer,
draft ID, seed and counter. The plain path requested five log
probabilities. The table gives median milliseconds for one decision
over 120,832 IDs. It excludes normalization, communication, the
device prefix check and any new draft.

| Logits | Plain before | Plain after | Draft before | Draft after |
|---|---:|---:|---:|---:|
| Uniform random in [−0.5, 0.5] | 11.55 | 2.21 | 11.57 | 2.25 |
| One likely ID, others lowered by 30 | 0.545 | 0.547 | 0.536 | 0.541 |
| 6,000 likely IDs, others lowered by 30 | 1.71 | 0.98 | 1.69 | 0.97 |
| Equal | 4.31 | 1.96 | 6.79 | 2.71 |
| Rounded to 25 levels | 11.39 | 2.18 | 11.42 | 2.18 |
| Uniform random in [−1, 1], every fifth ID masked | 9.98 | 1.87 | 9.97 | 1.86 |

For the diffuse first row the middle half of draft decisions spanned
11.37–19.01 ms before and 2.00–3.20 ms after. The upper tail includes
draws requiring the complete order. First-prefix decisions still take
the same path, and the two timing ranges overlapped for concentrated
rows. Ordering every row in advance had raised that case from 0.47 to
1.11 ms in an earlier control. Using one full comparison sort after a
miss still took 7.78 ms plain and 8.40 ms with a draft on diffuse rows.

The [host sampler](../src/sample/sampler.hpp) uses two stable 16-bit
passes only for untruncated rows with at least 32,768 present IDs
after a miss at 1,024. For 8,192 equal logits the histogram setup
regressed from 0.21 to 0.32 ms. At 32,768 IDs even equal rows improved
from 1.30 to 0.94 ms, while diffuse rows fell from 3.55 to 1.14 ms
and the 32,767-ID control held at 3.54 and 3.53 ms. These boundary
checks used 11 pairs. The working storage during sorting adds two
256 KiB histograms and four bytes per present ID to the candidate list.
The histograms are released before the prefix copies.

The [sampler tests](../tests/unit/sampler_test.cpp) compare all IDs
and original float bits to the comparison sort, including equal
logits, both zero signs, subnormals and masks. They check the same
resolving width through 65,536 candidates and the full list, a masked
draft, acceptance outside the first 100,000 IDs, residual selection
and exact counters. All 38 host sampler tests passed. The full gather
still transports 966,656 bytes per fallback and each rank checks the
same decision. The change leaves those costs intact.

## Partitioning the DFly corrections

The packed correction reads two replicated 3,072 by 6,144 matrices
for each sequential slot, or 56.62 MB per rank. An earlier proposal
to reuse the hidden half across slots required resuming an exact MMA
accumulator. A different partition can avoid splitting any dot product.
Let the four ranks each compute 768 complete gate and up rows, apply
the same SwiGLU roundings and exchange that activation before the down
projection. Apply the same partition to the anchor fusion projection.
This saves 42.47 MB per correction and 21.23 MB once per draft pass.

At 200 GB/s a depth-three pass could recover up to 0.74 ms before
exchange costs. Test for a local reduction of at least 0.35 ms and
measure how much remains in a four-rank replay. Controls use identical
inputs, ordinary replicated weights and the full sequential winner
scan. Reject a change that alters corrected logits, proposals,
confidence or the target state. Verify nonzero rank slices, more than
one request, padding and slot reuse.

### Four-way column gather

The graph uses the transport's compact four-way gather for both
projections. Each rank contributes a contiguous run of 768 channels
per request. A single request can consume those quarters in place.
For multiple requests one kernel transposes whole quarters into
request order. Each gathered activation has 6,144 bytes per request.
Eager execution and transports lacking this gather keep the replicated
products. Both paths reuse existing draft scratch and weight storage.

One GB10 ran the complete draft graph with synthetic zero matrices,
packed resident projections and rank-0 shapes. Disabling and enabling
the gather capability in the same binary selected the two paths.
Local buffers stood in for communication. The table averages the
two medians for each arm, each over 51 CUDA event measurements. The
control ran first and last. Times cover all five draft layers and
the sequential corrections, excluding the verifier and network.

| Requests | Depth | Cached tokens | Replicated ms | Partitioned ms | Saved ms |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 4,096 | 3.069 | 2.822 | 0.247 |
| 1 | 3 | 4,096 | 3.893 | 3.227 | 0.666 |
| 4 | 3 | 4,096 | 4.244 | 3.598 | 0.647 |
| 8 | 3 | 4,096 | 4.743 | 4.084 | 0.659 |
| 1 | 7 | 4,096 | 5.570 | 4.121 | 1.449 |
| 4 | 7 | 4,096 | 6.295 | 4.745 | 1.551 |
| 1 | 3 | 32,768 | 3.894 | 3.220 | 0.674 |
| 8 | 3 | 32,768 | 4.747 | 4.094 | 0.653 |

The two depth-three medians at one request and 4,096 tokens differed
by 0.008 ms in the control and 0.004 ms in the partitioned path.
Estimated projection traffic dropped from 681.5 to 532.9 MB per
pass, equivalent to 165 GB/s after partitioning. At that shape the
four extra gathers can cost up to 166 μs each on average before
the local saving is exhausted. At depth one the bound is 123 μs.

The [CUDA test](../tests/cuda/hy41_dfly_test.cpp) covers all four
owners using nonzero weights in one quarter at a time. Eager and
graph execution agreed on winner records, IDs and confidence through
slot reuse. Compute Sanitizer reported zero errors under memcheck
and initcheck. A separate full-width probe supplied each owner's
other three quarters from a replicated calculation on nonzero
synthetic data. For 1, 3, 4 and 8 requests across depths 1, 3 and
7 it compared every fusion output, SwiGLU result, FP32 base logit
and BF16 correction, plus proposals and confidence. All matched
bitwise. The 3-request case tested all four ranks independently.

### Reusing the correction output projection

At four ranks the last correction matrix has 30,208 rows of 128
weights. Its input width is below the packed MMA minimum of 1,024.
The fallback expanded the packed 5.80 MB into 7.73 MB of temporary
BF16 storage at every proposal before launching the ordinary MMA.
Expanding once at draft construction should remove about 13.53 MB of
traffic per proposal, or 68 μs at 200 GB/s. Preserve the same MMA and
require an exact match of every correction.

With only packed weights resident, the memory plan adds 7,733,248
bytes per rank to the draft allocation. One immutable expansion in
its tail serves all slots, depths, eager invocations and graph
replays. The stored resident image stays unchanged. Checkpoint and
dual residency already supply native BF16 rows.

The same single-device harness used synthetic packed inputs on both
arms. The control forced the ordinary per-call expansion on those
same matrices. Both used the compact graph gather and the ordinary
eager products at 4,096 cached tokens. Values are the averages of
two 41-run medians per arm, control first and last.

| Requests | Depth | Graph before ms | Graph after ms | Eager before ms | Eager after ms |
|---|---:|---:|---:|---:|---:|
| 1 | 1 | 2.828 | 2.771 | 3.271 | 3.206 |
| 1 | 3 | 3.228 | 3.056 | 4.164 | 3.960 |
| 8 | 3 | 4.102 | 3.903 | 5.037 | 4.867 |
| 1 | 7 | 4.065 | 3.606 | 5.945 | 5.517 |

The full-width comparison used nonzero corrections and checked both
operands of every corrected logit, draft IDs and confidence across
all four owners. The cached and on-demand results matched byte for
byte. The persistent CUDA test also exercises the cache against the
small independent host oracle. Memcheck and initcheck both passed.
The times exclude initial expansion, inter-rank transfer and target
verification.
