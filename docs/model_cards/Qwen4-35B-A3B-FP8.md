# Qwen4-35B-A3B-FP8 on DGPP

This documents how DGPP serves
[Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) —
the sparse 35B of the Qwen4 line (`Qwen4MoeForConditionalGeneration`,
`qwen4_moe`, the qwen4_exp text stack) with its BF16 vision tower — and, on
one Spark, the
[incoai/Qwen4-35B-A3B-DFlash2](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2)
block drafter beside it. Neither is a republished checkpoint: the engine
loads both releases as shipped.

## The checkpoint, as loaded

56 GiB across 33 shards. The routed experts are FP8 e4m3 with F32 scales on
128 × 128 blocks (the plain block-FP8 triples the reference stack's
DeepGEMM recipe expects); the rest — the Gated-DeltaNet projections, the
QSA layers, the shared expert, the PLE n-gram table, the lm head — is BF16
(`engine.bf16_weights: bf12+bf16` packs the BF16 decode weights lossless
12-bit). The default chain is exact. One lossy lever is shipped on:
`engine.prefill_fp8_experts` re-encodes the routed experts' triples at load
so every 128 × 128 block's scale is a power of two (E8M0, the reference's
own `requant_weight_ue8m0_inplace`) and runs the prefill's routed multiplies
on the block-scaled tensor cores against per-32 E8M0 activation codes —
lossy for the prefill only (the decode GEMV reads the same re-encoded
weights), validated at serving scale. `engine.prefill_bf16_partials` keeps
the down projection's ordered accumulation in BF16 partials, the form the
release's reference code has. The K/V pool is fp8 e4m3 codes
(`engine.kv_dtype: "fp8"`), half the bf16 pool's bytes.

## Architecture

40 layers at hidden size 2048: 30 Gated-DeltaNet layers (a 4-tap causal
conv, the swish output gate, an fp32 recurrent state) and 10 full-attention
QSA layers (16 query heads and 2 kv heads of 128, a sigmoid output gate,
rotate-half RoPE, θ = 10⁷), each followed by a SwiGLU MLP; 256 routed
experts top-8 plus a 512-wide shared expert with its sigmoid gate; PLE
gathered from the checkpoint's n-gram table. The context is 1,048,576
tokens. The BF16 vision tower (27 layers at 1152, 16 heads, patch 16,
spatial merge 2, output width 2048) is served for image inputs; its width
is cross-checked against the text model at load and its weights stay
resident (executed on image prefills only). The DFlash2 drafter is a
five-layer causal Qwen3 backbone (16 heads of 128, 2 kv heads, MLP 6144)
fed the target's residual at five taps ([19, 23, 27, 31, 35]) through a
split `fc`, two-tap dynamic grouped convolutions around its attention and
MLP, and a rank-256 top-16 selector walk that proposes a block of seven
drafts from one anchor; its block rows read one another causally
(`is_causal`), the same block-attention kernels the DSpark draft serves.

## Serving

**One Spark** (`cluster_qwen4-35b-a3b_fp8_w1`): the MTP recipe — one draft
layer at depth 2 behind the screened head, eight request slots (32 decode
rows), a 1,048,576-token fp8 K/V pool and a 6 GiB prefix arena; the memory
plan is 79.58 GiB of the node's 115.5 (68.75 with the fp8 pool as
shipped). The DFlash2 drafter world is the same template with
`--dflash-model incoai/Qwen4-35B-A3B-DFlash2 --draft-head screen
--mtp-schedule`: the block proposal recorded inside the graph step, the
drafter's 0.74 GiB of weights and five K/V planes in the shared pool (plan
70.64 GiB, 43.5 GiB headroom).

**Two Sparks** (`cluster_qwen4-35b-a3b_fp8_w2`): tensor parallel over the
experts, the attention heads and the 2 kv heads, MTP depth 3, the n-gram
table resident, the same 1,048,576-token pool shared by eight slots; 61.10
GiB planned a rank.

## Numerics and gates

`qwen_forward_test` fixture chain (`qwen_forward_fixture`, `_smoke`,
`_generate`, `qwen_decode_test` incl. chunked-prefill 8-row and
boundary-cut invariance, `qwen_qsa_prefill`) passes on the WIP stack, and
the `qwen_qwen4moe` chain runs the Qwen4MoeForConditionalGeneration
detection and the loader's UE8M0 re-encode (`engine.prefill_fp8_experts`)
end to end (fixture → smoke → pure-python reference → dump parity);
`unit_tests` green except a pre-existing QAD snapshot-drift case; the
vision tower's config (depth/width/heads, the image delimiters, the
width cross-check) is unit-tested. The vision numerical gate
(`qwen_vision_reference.py` against the live checkpoint's tower) and an
end-to-end image request are not yet run on the weights. The eval
gate at serving scale: HumanEval 153–155/164 (94.5 %), GSM8K 293–294/300
(98.0 %), extraction 100/100; the plain (no-MTP) boot's transcripts match
the shipped ones on 5/5 classes. w2 TP parity is blocked on this node
(single-node cluster). The reference-dump bitwise parity is deferred (the
pure-python head-logits pass over the 248k vocabulary is prohibitively
slow); the eval gate and transcript smoke are the substantive quality
checks. The DFlash2 drafter world's C1 transcripts are recorded in
`/tmp/opencode/qwen4_dflash2c` (untracked).

## Measurements

The serving numbers are the
[benchmarks page](../benchmarks.md)'s Qwen4-35B-A3B rows, measured on the
template as shipped at revision `67c0e74b` (2026-12-09, binary
`7993e4dd…`): cold prefill 0.290 / 0.877 / 2.743 / 11.313 s at
512 / 2K / 8K / 32K (0.33–0.34 ms/tok at 8K and 32K); decode (wall tok/s,
engine in parens) at C1/C2/C4/C8 — prose 70.9 (73.2) / 91.2 / 140.5 /
182.2, code 83.8 / 114.1 / 181.3 / 231.0, json 97.7 / 135.2 / 193.4 /
251.8, math 85.4 / 125.3 / 183.6 / 234.0, chat 68.6 / 96.6 / 152.5 /
201.7. Context matrix 98.0 tok/s at 0 ctx falling to 67.9 at 512K; the
full method and the per-leg validity are
[docs/qwen4_35b_a3b_perf_plan.md](../qwen4_35b_a3b_perf_plan.md).