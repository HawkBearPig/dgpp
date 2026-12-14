# Comparing KV storage against BF16

The `inkling2_kv_quality` executable measures the effect of storing and
reconstructing keys and values on next-token distributions. It links the
[Seppia encoder](https://github.com/sfumato-ai/seppia/tree/0184826d8c66d70f8e8727e40106b0bf2bb6013e/src/kernels/attn)
only in an optional test target. The server gains no new KV format or
dependency. See the [SealKV paper](https://arxiv.org/abs/2612.02036) and
[Seppia's implementation notes](https://github.com/sfumato-ai/seppia/blob/0184826d8c66d70f8e8727e40106b0bf2bb6013e/docs/sealkv.md)
for the codec and their evaluation.

## Reproduce

Use a configured CUDA build, Python with `tokenizers`, a local
`thinkingmachines/Inkling-2-Mini` snapshot and a separate Seppia source
directory. The pinned code uses Seppia's internal headers. Keep its
[license](https://github.com/sfumato-ai/seppia/blob/0184826d8c66d70f8e8727e40106b0bf2bb6013e/LICENSE)
with the checkout. The example assumes `CHECKPOINT` is the model directory
and `SEPPIA` is a fresh destination outside the dgpp source tree.

```sh
git clone https://github.com/sfumato-ai/seppia.git "$SEPPIA"
git -C "$SEPPIA" checkout --detach 0184826d8c66d70f8e8727e40106b0bf2bb6013e
cmake -S . -B build -DDGPP_SEPPIA_SOURCE_DIR:PATH="$SEPPIA"
cmake --build build --target inkling2_kv_quality -j 8
python3 scripts/prepare_data.py download
out=$(mktemp -d)
python3 scripts/kv_quality.py "$out/positions.csv" --checkpoint "$CHECKPOINT" \
    --binary build/inkling2_kv_quality --steps 64
python3 scripts/kv_quality.py "$out/positions.csv" --report-only
```

The script prints the hashes of the token input and binary. To remove the
optional target, reconfigure with `cmake -S . -B build -UDGPP_SEPPIA_SOURCE_DIR`.
The runner also accepts token input directly on stdin. Each case contains
a name, a prompt length, a continuation length, a BF16 repeat flag (0 or 1),
the prompt IDs, then the continuation IDs, all whitespace separated. Use
one more continuation token than the number of predictions to score.

## What changes

Inkling runs resident on one GPU, with native expert activations, batch
size one, no draft, no prefix reuse and a 4,096-token prefill chunk. Every
case starts a fresh session. Only the eight global attention visits change.
All 40 local visits stay BF16. The test writes reconstructed BF16 values
back to the paged cache after each forward. A later prefill chunk therefore
sees earlier quantization errors. Each eligible row is converted once.
The prefill logit is excluded. Every variant receives the same real tokens
during decode, even after a top-token mismatch.

| Variant | Global KV rows affected | Operation |
|---|---|---|
| BF16 repeat | None | Rerun identical input as a determinism check |
| `rotated_bf16` | Sealed interior | Rotate, round to BF16, invert, round to BF16 |
| `fp8` | All prior rows | dgpp E4M3 with separate FP32 scales for K and V per head and token |
| `fp8_middle` | Sealed interior | Same FP8 round trip |
| `seal4` | Sealed interior | Seppia K4V4 pack, decode, invert the rotation and round to BF16 |

The interior starts at token 128 and ends at Seppia's `seal_boundary`.
The sink and recent rows remain in the original basis. A short control
crosses the first seal boundary. Before any eligible rows exist, the test
requires every logit to agree exactly with BF16. The control and BF16
repeats are excluded from the averages.

All variants use dgpp's BF16 attention. Seppia's fused attention works in
the rotated basis and avoids this per-row inverse rotation and BF16 store.
The experiment isolates storage perturbations under a common attention
implementation. The rotation control measures sensitivity to this extra
rounding. Its KL cannot simply be subtracted from Seal4's. The executable
still allocates a BF16 pool, so it cannot measure memory savings or speed.

## Interpreting the scores

At each position use the full vocabulary at temperature one. Report
`KL(BF16 || candidate)` in nats, nearest-rank p95, the maximum and greedy
top-1 agreement. The CSV includes BF16's lead over its runner-up (`gap`),
BF16's preference over the candidate pick (`loss`) and the reverse
preference under the candidate (`lead`), all in logits. A small BF16
margin can explain a changed pick even when the distributions are close.
`ΔNLL` is the mean change in negative log probability of the actual next
token, in nats. Lower is better.

The default sample has four 3,584-token passages, two 8,192-token passages
and two 16,384-token passages, drawn from GSM8K solutions, HumanEval
reference code, the benchmark guide and the C++ session implementation.
There are 64 consecutive predictions per passage. Treat the eight passages
as paired examples. Adjacent positions are correlated. This measures
distribution fidelity, without establishing downstream task accuracy or
quality on a second architecture.

The model adapter supplies the cache planes and session calls. The
round-trip helper operates on `KvCache` views. The pinned external packer
requires eight KV heads of width 128. Check the head shape and the model's
position encoding before applying these measurements to another family.

## Initial check on one GB10

The 64-step sample used Inkling revision
`b85c3cfa615fc413cc9af3379f491b963f3b586a` and the experiment changes on
dgpp base `5dcecdc8d2b2eed9ac3959e0b943e26b777d7623`.
The input SHA256 was
`c5e223f01708a32c36ef322b0b53ec46364d377083b0e385eca0b6b7c1bed8e2`
and the executable SHA256 was
`c86a4db022a835bec2ccf91ebff625dac56ef2c32eb9a2e5773c79b79912de7a`.
The two source passages come from the checkout, so the input hash can
change when those files are edited.

| Global storage | Mean KL | p95 KL | Top-1 matches / 512 | Mean ΔNLL |
|---|---:|---:|---:|---:|
| BF16 reference | 0 | 0 | 512 | 0 |
| Rotation and BF16 rounding | 0.005215 | 0.014430 | 501 | +0.00093 |
| FP8 throughout | 0.005170 | 0.018569 | 498 | −0.00113 |
| FP8 on the sealed rows | 0.003819 | 0.021184 | 498 | −0.00468 |
| Seal4 | 0.005254 | 0.021070 | 500 | +0.00535 |

FP8 on the same rows had lower mean KL than Seal4 on each passage.
The two extra top-1 matches for Seal4 are weak evidence. One C++ position
at prefix length 16,387 accounts for much of the mean KL in three runs.
For sensitivity, excluding just that position gives mean KL of 0.003503
for the rotation control, 0.003834 for full FP8, 0.003766 for interior FP8
and 0.004452 for Seal4. The table includes every position.

For capacity estimates, 16 pairs of 128-wide K and V rows take 2,256
bytes with Seal4, including scales and the shared mean, versus 4,224
bytes with per-head FP8 or 8,192 bytes with BF16. These figures exclude
the sink, tail, local visits and allocator overhead. Confirm quality on
additional checkpoints, long-range retrieval and representative tasks
before considering a serving implementation.
