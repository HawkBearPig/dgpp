# Muse Glimmer 1.5 NVFP4

## Checkpoint survey, 2026-12-19

The [target](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4/tree/10be8b0abc62ea899ac715f7d9ad29517b203604)
and [assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant/tree/29586efd3008f8df8f0c6fd573ec283e3cd85e43)
are separate ModelOpt checkpoints. I checked the five target shard headers
and the assistant header against their configs and the target's
[quantization specification](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4/blob/main/qat_quantization_spec.json).
The [Muse runtime](https://github.com/meta-models/muse-inference/tree/0cad95b10701044ebd21a02d49736fc519d7fbbc)
uses [ExecuTorch](https://github.com/pytorch/executorch/tree/3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574/examples/models/muse-glimmer)
for execution. Use the [Transformers layout](https://github.com/huggingface/transformers/blob/main/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py)
for the HF weights, including split-half RoPE.

| Component | U8 bytes | E4M3 bytes | BF16 bytes | F32 bytes |
|---|---:|---:|---:|---:|
| Text | 13,926,694,912 | 1,740,836,864 | 2,782,208 | 2,296 |
| Vision | 380,313,600 | 1,202,995,200 | 147,461,120 | 200 |
| DFlash2 | 1,277,952,000 | 159,744,000 | 432,511,488 | 144 |

Each of 52 dense decoder layers has width 6656, 32 query and two KV heads
of width 128, a 4096-wide sigmoid attention gate and a 19968-wide SwiGLU.
The untied embedding and output matrices each have 202048 rows. The 39
local layers use a 2048-token causal window and base 500000 RoPE. Every
fourth layer is global with no rotation. Normalize the raw embeddings and
Q/K without weights, multiply normalized Q by 3.87, and use centered
RMSNorm weights on both sides of both residual branches. The post eps is
1e-8, the other eps 1e-5. The final norm uses an ordinary weight. Scale
the logits by 0.19611613513818404 before the tanh cap of 20.

## Execution and checks

* Preserve E2M1 pairs and one E4M3 byte per 16 columns. Convert the
  multiplicative ModelOpt weight_scale_2 to the divisor expected by the
  engine. Validate the common scale for Q, K, V and gate before packing.
  Use the shipped MLP input_scale values with native activation quantization.
  The attention and vocabulary projections take BF16 inputs.
* Partition query and FFN rows and the matching output columns on 1, 2
  and 4 ranks. At four ranks the two ranks in each KV group read the same
  KV rows. Fold the two branch outputs before post-normalization. Partition
  the vocabulary for distributed sampling. Use the shared session, paged
  BF16 cache, graph capture and prefix machinery.
* The assistant taps layer outputs 1, 13, 25, 37 and 49. It uses raw
  embeddings and logits, five bidirectional layers and a 256-wide selector.
  Bound the proposed prefix to the engine's verification capacity. The
  two-bit screen is for proposals only. Test against plain target output.
* Validate an independent small forward, the real checkpoint and TP rank
  streams before tuning. Profile the projections, attention, reductions,
  assistant and head. Compare measured time with bytes streamed and retain
  changes only with evidence. Run the shipped templates in isolation using
  the [benchmark method](benchmarks.md#workload-and-timing) before publishing.

## NVFP4A16 Hybrid

[Hybrid revision 4be64d3](https://huggingface.co/HawkBearPig/Muse-Glimmer-1.5-30B-NVFP4A16-Hybrid/tree/4be64d3e701a2545d53274615b2fc1fdbcbc0c24)
uses the same topology and vision stack. The ModelOpt map declares
eight group-16 W4A16 projections per layer and leaves the embedding and
head in BF16. The hybrid loader keeps the two NVFP4 planes in 64 × 128
panels. Each group of 64 output rows retains its source FP32 multiplier,
including across Q, K, V and attention gate boundaries. The MLP consumes
BF16 activations throughout. This format has its own resident image ID.

Each weight is the E2M1 value times its E4M3 block scale times that
multiplier, rounded once to BF16. The fused kernel reconstructs pairs in
registers and accumulates with BF16 tensor cores in ascending K order.
Through 768 input rows it schedules neighboring 64-row tiles against the
same weights for L2 reuse. Larger prefills expand one matrix at a time
into a reusable BF16 buffer for cuBLASLt. Different GEMM reduction orders
can change low bits across that boundary.

BF12 stores a sign and mantissa byte plus a four-bit exponent code per
weight. Exceptions retain the original bits. DGPP builds the two-bit
proposal screen before releasing the BF16 head. Embedding lookup expands
only requested rows. Candidate rescoring and target verification read the
packed head directly, including the last 512 columns. Up to 64 verification
rows share one pass over the head. Norm vectors stay in BF16, as do the
vision and assistant tensors that use their own specialized operators.

The independent fixture applies different projection scales while
preserving the exact represented matrix. The projection test also uses
non-power-of-two multipliers and checks partial tiles. The BF12 tests
include repeated token IDs, exponent escapes, uncompressed exception
rows and the 6,656-column Glimmer head.

## Profiling the serving graph

On an otherwise idle GB10 world, prefix the head command with
`--head-wrap "nsys profile --trace=cuda --sample=none --cpuctxsw=none --cuda-graph-trace=node -o $report"`.
Use the same prompts in every build. Measure a single request and a
batch of eight separately. Include one cold 4,096-token prompt. Stop
the deployment and check the operation streams before changing worlds.

In the CUDA kernel trace, use successive target logit transforms as
pass boundaries. Count target rows from the normalization grid and
exclude warmup, prefill and changes of batch size from decode.
The commit kernel can occur once **per slot**, so counting it as one
pass understates batch latency. Programmatic launch dependencies let
neighboring kernels overlap. Measure elapsed pass time separately from
the sum of kernel durations.

The following profiling observations guided the implementation. These
are short diagnostics, independent of the public serving benchmark.

| Site | Before | After | Observation |
|---|---:|---:|---|
| TP1 draft screen, 64 rows | 25.89 ms | 2.94 ms | Staging all 6,656 activation bytes per row limited the integer screen to four rows per launch. Streaming 256 columns through shared memory lets up to 32 rows share each read of the codes. |
| TP1 prefill MLP products, 4,096 tokens | 1,060 ms | 785 ms | Use TMA for large row groups. Retain the original k64 chain and BF16 rounding. |
| TP4 decode reductions, 64 rows | 21.67 ms | 18.15 ms | At 832 KiB per residual, reduce four owned quarters then gather the rounded outputs. Smaller messages keep the single-stage path. |
| TP4 median pass, 64 rows | 74.65 ms | 64.28 ms | The measured pass includes both the target and the next draft. |
| TP1 median pass, 64 rows | 155.32 ms | 131.14 ms | The screen accounts for most of the difference. |

The original dense MLP kernel read a 64-byte code slice and eight
scale bytes from each output row at each step of 128 inputs. At the
full gate and up shape with eight rows this sustained 173 GB/s. The
same kernel reading contiguous tiles reached 209 GB/s. The rank-local
image stores each plane in 64-row panels, then by step, with no second
copy of the weights. Decode stages one panel. A three-dimensional TMA
map fetches four panels for prefill. Native and BF16 activation modes
have distinct resident image versions.

| Ranks | Baseline at 8 rows | Packed at 8 rows | Baseline at 64 rows | Packed at 64 rows |
|---:|---:|---:|---:|---:|
| 1 | 105.77 ms | 91.24 ms | 155.32 ms | 117.35 ms |
| 2 | 62.54 ms | 55.13 ms | 100.40 ms | 80.43 ms |
| 4 | 37.45 ms | 33.24 ms | 74.65 ms | 60.43 ms |

These medians use the same seven proposals per request and 32 screen
blocks per rank. On one rank the 52 MLPs stream 11.66 GB in 58.74 ms
at eight rows. That is 199 GB/s, or 85% of the 233 GB/s measured by
the read-only bandwidth test. At four ranks and 64 rows, reductions
take 18.18 ms per pass and the MLP products take 16.32 ms. The draft
head spends a further 4.82 ms rescoring candidates. This comparison
motivated the screen and scheduling measurements below.

A separate timed kernel test on eight rows measured 12.3–12.8 µs for
residual normalization. Loading the residual and post-normalization
weights before the first reduction brought this to 4.1 µs. The summation
order and the intermediate BF16 roundings stay the same.

The final matched profiles at 32 screen blocks and seven proposals
gave these median pass times. The controls used the same prompts as
the initial profiles. Normalization time at eight rows fell from
2.39 to 0.39 ms per four-rank pass.

| Ranks | Eight rows | 64 rows |
|---:|---:|---:|
| 1 | 88.97 ms | 114.51 ms |
| 2 | 52.74 ms | 78.31 ms |
| 4 | 31.08 ms | 59.90 ms |

## Template choices

These short checks used the five timed classes at 128 tokens each.
Ratios compare the geometric means of the class rates. The comparisons
used fresh launches, fixed seven-token verification and identical
prompts. Changing the screen from 32 to eight blocks of 128 candidates
per rank preserved all 45 greedy outputs in each world.

| Ranks | C1 change | C8 change | C8 decode passes before and after |
|---:|---:|---:|---:|
| 1 | 0.0% | +2.2% | 240 and 240 |
| 2 | +0.3% | +7.4% | 252 and 252 |
| 4 | +2.6% | +12.0% | 255 and 257 |

On four ranks, reducing the cap from eight to four improved the C8
geometric mean another 1.9% but reduced chat throughput. Keep the wider
candidate pool at eight. At this cap the four-rank schedule with a
30 ms base cost and 0.5 ms per row improved the C8 mean 2.3% versus
fixed verification. The largest gains came on prose and chat, which
seldom accepted the last proposals. C1 changed by less than 0.1%.
The one- and two-rank examples retain the measured fixed depth.

A larger minimum prefill chunk could amortize the cost of reading the
weights when no decoder is active. The table gives median seconds for
two matched cold prompts per length. With less than a 1% change at 8K
on each world, the examples keep the default 1,024-token idle floor so
a new request can enter sooner.

| Ranks | 2K at 1,024 | 2K at 4,096 | 8K at 1,024 | 8K at 4,096 |
|---:|---:|---:|---:|---:|
| 1 | 0.943 | 0.939 | 5.114 | 5.152 |
| 2 | 0.750 | 0.716 | 3.441 | 3.427 |
| 4 | 0.630 | 0.578 | 2.644 | 2.646 |

## Validation

The fixture compares both activation modes end to end against a NumPy
reader of the serialized weights. The reference rounds the reciprocal
of each block scale to FP32 before multiplying the input. Direct
division changes two packed bytes in the first down projection at
E2M1 ties. On the four-layer fixture those changes alone propagated to
a 12.5% relative difference in the logits. With matching rounding all
four BF16 residuals agree exactly and the logits agree within 1e-7
relative L2 in both modes.
The CUDA checks compare the screen's maxima and selected candidates
bitwise against the integer implementation and the small dense products
against the grouped kernel. The session check rejects two proposed tokens
and compares the resumed logits to independent one-token calls.
