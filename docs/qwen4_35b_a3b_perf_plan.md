# Qwen4-35B-A3B performance plan (2026-12-08)

Working plan for prefill and decode on `Qwen/Qwen4-35B-A3B-FP8` (w1 template,
`deploy/cluster_qwen4-35b-a3b_fp8_w1.example.json`). Architecture and port
record: [qwen4_35b_a3b_plan.md](qwen4_35b_a3b_plan.md). Benchmark method of
record: [benchmarks.md](benchmarks.md).

## Status

| Phase | Item | State |
|---|---|---|
| 1 | WIP lever gates (forward check, chunk invariance, w2 parity) | fixture gates pass (forward/smoke/decode/QSA); eval gate passes (humaneval 94.5, gsm8k 98.0, extract 100); w2 blocked (single node, cluster resolves to 127.0.0.1) |
| 1 | Template keys + published campaign | keys added; campaign DONE (ok=true, opstreams_match=true, 19:28-20:05), re-run 2026-12-09 at `67c0e74b` with the decode levers (`ok=true`, plain boot `ok=true`) — see "Published rows" below |
| 2 | Decode step profile (nsys, graph-node trace) | done (see below) |
| 3a | a8w8 expert tile tuning | DONE — sweep stages×prefetch at 8K shapes; stages=3/prefetch=8 wins \
  (gate_up 48.56 TFLOP/s +3 %, down 43.44 TFLOP/s +9 %); kDefaultPrefetch \
  4->8 in src/kernels/moe_a8w4.cu; build-release/dgpp-serve rebuilt |
| 3b | Dense FP8 rate + coverage | DONE (partial) — vectorized dequant_blocks kernel (16x elements/thread). fp8_gemm \
  measured at Qwen4 shapes: gate/up 61 TF vs cuBLAS 75 TF, down 40 TF vs cuBLAS 54 TF. \
  quant+fp8 is 2x SLOWER than dequant+cuBLAS for gate/up (n=512 < 1024 threshold) due to \
  activation quantizer overhead — fp8_gemm path is NOT beneficial for Qwen4 gate/up. \
  dequant_blocks vectorized: one thread processes 16 elements via uint4 weight load. \
  Remaining: weight caching (skip re-dequant of constant weights), fp8_gemm kernel \
  tuning for narrow k (down: only k/kBK=8 pipeline steps). |
| 3c | GR/hyper-connection fusion | TESTED, NOT BENEFICIAL for prefill — the 2D-grid kernels land, but the fused \
  GEMV loses cuBLASLt's reuse across row chunks (1.0 vs 0.33 ms/tok); layers.cpp keeps the \
  unfused path (see "Remaining work"). |
| 3d | QSA indexer + GDN occupancy | QSA DONE — lowered stripe_first threshold (was dead code at 8K-32K), \
  tail_seed 4 tokens/block, compress_write 4 pools/block; validated end-to-end \
  AND via qsa_prefill_bench: 8K ctx ~3.20→2.37 ms (26% faster, 0 mismatches), \
  32K ctx ~3.23→2.45 ms (24% faster, 0 mismatches). GDN: idle warp handling in \
  diagonal-block T inversion DONE (validated, no crash). Removing tb init loop \
  caused cudaMemsetAsync crash — reverted. |
| 4a | Expert GEMM bandwidth (`moe_slot_*`) | kPair tested, default-OFF (register pressure negates DRAM win: \
  121-127 vs 87-89 ms/step at c=8). kBatch sweep tested: 16 worse than 8 \
  (~120 vs ~87 ms/step). Remaining: kRows>1 tensor-core GEMV (batch multiple \
  activation rows per weight row), expert-slot scheduling (reverted previously). \
  gate_up: 9.4 ms/pass (22.6%, ~105 GB/s vs ~200 GB/s reachable), down: 3.9 \
  ms/pass (9.5%). |
| 4b | Prefetch/residency policy (`l2_prefetch`) | DONE — `l2_prefetch: false` in template (~10-15% faster at c=8, 107 vs 124 ms/step). |
| 4c | MTP depth A/B + `mtp_schedule` | DONE — `mtp_depth: 2` in template (~30% better per-step latency at c=8). `mtp_schedule` tested (~8% better), kept off by default (marginal). |
| 4d | PLE gather + `fp8_head: mma` | DONE — `fp8_head: "mma"` in the test and w1 templates. The 2.0 ms/pass \
  `scale_gemv` launch (n = vocab 248320, k = 2048, grid 31040, 2.18 ms measured at m=3: \
  508 MB at 233 GB/s) is the LM head's GEMV form, not the PLE gather; with `draft_head: screen` \
  the draft's head is masked, so this is the verify head. A/B, same binary, c=8: \
  192.6/190.9 -> 205.3/207.6 tok/s engine decode (+7.5 %), 84-86 -> 78-79 ms/pass; c=1 \
  75.1-76.0 -> 75.1-75.4 (unchanged). Eval gate (seed 20260908, no-think, c=6): humaneval \
  155/164, gsm8k 292/300, extract 100/100 — equal to the gemv rows within ±1 problem. \
  200-token greedy transcript byte-identical. |
| 4e | Dual-grid scales (decode) | DONE — compact 128x128 F32 grid beside the re-encoded 32x32 one \
  (`QuantMatrix::scales_compact`, +0.01 GiB); the decode GEMV reads the compact grid \
  (bitwise: same values), a8w8 prefill keeps the 32x32 grid. A/B in one binary at c=8: \
  187.1/187.2 -> 192.6/190.9 tok/s engine decode (+2.7 %); c=1 74.3 -> 75.1-76.0 (+1.9 %); \
  c=8 88 -> 85 ms/pass; transcript byte-identical; loader_format bit 32. |
| 5 | NVFP4/INT4 experts (decision) | deferred |

## Baseline (dev A/B, 2026-12-08)

Cold prefill, GSM8K prompts, seed 7, median of 3 (`runs/qwen4_fp8x/NOTES.md`):

| config | 2K | 8K | 32K |
|---|---|---|---|
| default chain | 0.42 ms/tok | 0.36 | 0.36 |
| `prefill_fp8_experts` | 0.39 | 0.34 | 0.34 |
| + `prefill_bf16_partials` | 0.38 | 0.33 | 0.33 |
| vLLM reference | ~0.24 | ~0.17 | ~0.15 |

Decode (c=1, 256-token greedy): 34 ms/pass, 2.48 tok/pass, 73 tok/s,
acceptance p1/p2/p3 = 71/46/31 %.

nsys prefill attribution (default chain, 35.3 s GPU, ~100 % busy): routed
expert GEMM 31.9 %, dense FP8 stack 15.4 %, MoE support 13.6 %,
GR/hyper-connections 11.3 %, QSA 10.2 %, GDN 9.8 %, cuBLASLt 3.7 %, other
~4 %. Chunk policy and PLE prestage are closed (measured; do not revisit).

## Phase 1 — Lock in the wins (done 2026-12-08)

1. Gates for the WIP stack (`prefill_fp8_experts` + `prefill_bf16_partials`):
   fixture gates pass (`qwen_forward_fixture`, `qwen_forward_smoke`,
   `qwen_decode_test` incl. chunked-prefill 8-row and boundary-cut invariance,
   `qwen_qsa_prefill`), `unit_tests` 576/577 (the one failure is a pre-existing
   QAD snapshot-drift case). Eval gate passes (see baseline table). w2 TP
   parity is **blocked**: `scripts/cluster_env.sh` resolves nodes to only
   `127.0.0.1` — a single node, so there is no second rank to compare against.
2. Template keys added (`prefill_fp8_experts: true`, `prefill_bf16_partials:
   true`, after `prefill_fp8_gemm`) in
   `deploy/cluster_qwen4-35b-a3b_fp8_w1.example.json`; keys verified wired in
   `apps/dgpp_serve.cpp` (engine JSON + `--prefill-*` flags).
3. Campaign `Qwen4-35B-A3B-FP8-w1` ran on idle fabric (vLLM stopped, dgpp
   server stopped first):
   `scripts/serve_campaign.py run --config deploy/cluster_qwen4-35b-a3b_fp8_w1.example.json --out /tmp/opencode/qwen4_campaign`
   → `ok: true`, `opstreams_match: true` for both the main phase and the plain
   (no mtp / no drafting keys) phase.

### Published baseline (Phase 1)

Source revision `4fb65cbd`, binary sha256 `c913b0cc…`.
Record dir: `/tmp/opencode/qwen4_campaign` (untracked, not force-added).

Prefill (8K / 32K prompts, seed 7): **0.33 ms/tok (~3030 tok/s)** across all
eight 8K/32K samples — matches the `prefill_fp8_experts`+`prefill_bf16_partials`
dev baseline (0.33 ms/tok at 32K).

Decode (wall tok/s, engine tok/s in parens):

| class | c=1 | c=2 | c=4 | c=8 |
|---|---|---|---|---|
| prose | 63.8 (66.0) | 73.4 (74.9) | 106 (106) | 123 (126) |
| code | 85 (88.5) | 108 (111.6) | 154 (159) | 177 (183) |
| json | 103 (109) | 137 (144) | 170 (177) | 202 (209) |
| math | 89.5 (94.6) | 123 (128) | 155 (160) | 182 (188) |
| chat | 62 (64) | 82 (84) | 120 (123) | 146 (149) |

Eval gate:
- humaneval 155/164 = 94.5 % (baseline 94.5)
- gsm8k 294/300 = 98.0 % (baseline 97.7)
- extract 100/100 = 100 %

### Published rows, revision `67c0e74b` (2026-12-09, dual-grid + mma head)

Source revision `67c0e74b8b2eba5a22ae263c342c0eb8dd408e0c`, binary
`build-release/dgpp-serve` sha256
`7993e4dd30341026d2910fff258606b06299eb20e450e121f1983b3afea52d59`.
Record dir `benchmarks/results/qwen4_w1_2026-12-09` (untracked).
`serve_campaign.py run --config deploy/cluster_qwen4-35b-a3b_fp8_w1.example.json`
→ `ok: true`, `opstreams_match: true` on the shipped boot and on the plain
boot; every rank at zero swap before and after; zero cached tokens in every
cold probe; the resident image cache was off (`DGPP_RESIDENT_CACHE=off`, a
boot-only setting — the fabric had 34 GiB free against the image's 34 GiB).

Cold prefill: 0.290 s (512) / 0.877 s (2K) / 2.743 s (8K) / 11.313 s (32K),
i.e. **0.33–0.34 ms/tok** at 8K and 32K, the same as the Phase 1 rows; the
two decode levers do not touch the prefill chain.

Decode (wall tok/s, engine tok/s in parens):

| class | c=1 | c=2 | c=4 | c=8 |
|---|---|---|---|---|
| prose | 70.9 (73.2) | 91.2 (93.5) | 140.5 (146.2) | 182.2 (187.2) |
| code | 83.8 (87.8) | 114.1 (118.8) | 181.3 (188.6) | 231.0 (240.0) |
| json | 97.7 (103.2) | 135.2 (141.4) | 193.4 (202.0) | 251.8 (262.5) |
| math | 85.4 (90.3) | 125.3 (131.9) | 183.6 (192.0) | 234.0 (243.9) |
| chat | 68.6 (71.1) | 96.6 (99.9) | 152.5 (157.7) | 201.7 (208.3) |

Against the Phase 1 rows: engine decode at c=8 +48 % (prose), +31 % (code),
+26 % (json), +30 % (math), +40 % (chat); c=1 is flat to +11 % on three
classes and 5 % lower on json/math (the head's reassociated sums move a few
picks). Context matrix: 98.0 tok/s at 0 ctx, 93.0 at 32K, 91.8 at 64K, 88.4
at 128K, 81.3 at 256K, 67.9 at 512K; cold prefill 0.107 / 10.921 / 22.436 /
51.477 / 130.259 / 370.510 s.

Quality: humaneval 153/164 (4 cut at the cap, 3 retried, 2 pass), gsm8k
293/300, extract 100/100; api 9/9; the plain (no-MTP) boot's transcripts
match the shipped ones on 5/5 classes.

The WIP levers (`prefill_fp8_experts` + `prefill_bf16_partials`) are
validated at serving scale and become part of the published baseline.

Note: the reference-dump bitwise parity (`qwen_forward_test --checkpoint-dir
--dump-file`) could not complete — the pure-python head-logits pass over the
248k-vocab checkpoint is prohibitively slow (ran ~25 min without finishing),
and the earlier full-disk episode killed the in-flight dump. The eval gate +
transcript smoke are the substantive quality checks here; bitwise parity via
the dump is deferred until a faster reference path exists.


## Phase 2 — Profile decode (done 2026-12-08)

The server does not wire `DGPP_STEP_TIMING` (that instrument belongs to
`glm_gen_check`), so the profile is nsys with `--cuda-graph-trace=node`
(graph replay expanded into per-node kernels), c=1, 128-token greedy
probes, plus the retire logs.

Retire stats: c=1 35 ms/pass, 2.43 tok/pass, accept p1/p2/p3 = 70/46/28 %;
c=4 75 ms/pass, 2.34 tok/pass, accept 71/40/23 %. Kernel trace over a 5 s
decode window (~137 passes): 168 k kernels, **1,226 kernels/pass across 174
streams**, summed durations 114 % of wall (overlapped).

Per-pass kernel time (summed over streams, / 137 passes):

| family | ms/pass | share | launches/pass |
|---|---|---|---|
| `moe_slot_gate_up_swiglu` | 9.4 | 22.6 % | 40 |
| `l2_prefetch` (weight streaming) | 8.0 | 19.4 % | 161 |
| `mma_gemv` (dense stack) | 6.2 | 14.9 % | 151 |
| `moe_slot_down` | 3.9 | 9.5 % | 40 |
| `gr_act_up_mix` + `gr_down_inject` | 4.0 | 7.0 % | 164 |
| `scale_gemv` (PLE gather, 1 launch × 2.1 ms) | 2.0 | 4.7 % | 1 |
| `head_screen` (sampling) | 1.7 | 4.0 % | 2.8 |
| `moe_grouped_a8w4` (draft experts) | 1.2 | 2.8 % | 1.8 |
| `kda_recurrent` + shared experts + norms | ~3.2 | ~8 % | — |

Conclusions:

- The step is **GPU-work bound, not host-gap bound**: summed kernel time
  (41 ms) exceeds the 34.6 ms pass. The earlier Flash-Next "chain-bound at
  T=1" reading does not carry over.
- Expert GEMMs are 37.6 % of the pass. `moe_slot_gate_up_swiglu` moves
  ~25 MB per launch in 239 us = **105 GB/s effective** (vs ~200 GB/s
  reachable): halving it is worth ~4.7 ms/pass (+16 %).
- `l2_prefetch` is 19.4 %: 161 prefetch launches/pass on the streaming
  loader. It overlaps compute but competes for DRAM; a residency/prefetch
  policy pass is the second lever.
- PLE gather (`scale_gemv`, 2.1 ms) and sampling (`head_screen`, 1.7 ms)
  are each ~5 % — the `fp8_head: mma` A/B covers the latter.
- The trace ran with the pure-python reference dump resident (~58 GB), so
  prefetch/PLE timings are if anything pessimistic; the expert-GEMM share
  is unaffected.

## Phase 3 — Prefill kernels (rank order)

- **3a. a8w8 expert tiles** (`src/kernels/moe_a8w4.cu`): DONE. Kernel templated on
  tile geometry (`BM, BN, BK, kStages, kPrefetchStages, kThreads`); public
  wrappers keep the default geometry; a runtime-dispatch sweep entry
  (`launch_moe_grouped_a8w8_bf16_geo`) added + declared in
  `src/kernels/moe_a8w4.hpp`. Bench harness in
  `benchmarks/micro/moe_prefill_bench.cu` (`--weights fp8`), builds only in
  `build-ci` (`build-release` has `DGPP_BUILD_BENCHMARKS=OFF`).
  
  Baseline (default 64/128/64, stages 3, prefetch 4) at Qwen4 8K shapes
  (8192 tokens, 256 experts top-8, 65536 rows, max_rows 295):
  gate_up n=1024 k=2048 = 5.91 ms / 46.5 TFLOP/s; down n=2048 k=512 =
  3.43 ms / 40.1 TFLOP/s (~20 % of dense FP8 peak — issue-rate bound, not
  DRAM bound).
  
  Sweep (gate_up / down, ms / TFLOP/s):
  | stages | prefetch | gate_up | down |
  |---|---|---|---|
  | 3 | 4 (default) | 5.83 / 47.13 | 3.46 / 39.77 |
  | 4 | 4 | 6.06 / 45.36 | 4.21 / 32.64 |
  | 5 | 4 | 6.24 / 44.04 | 4.22 / 32.61 |
  | 3 | 8 | **5.66 / 48.56** | **3.16 / 43.44** |
  | 4 | 8 | 6.01 / 45.77 | 3.84 / 35.83 |
  | 5 | 8 | 5.94 / 46.31 | 4.07 / 33.76 |
  
  Winner: stages=3, prefetch=8 — gate_up +3.0 % (48.56 TFLOP/s), down +9.2 %
  (43.44 TFLOP/s). Prefetch distance is the lever; deeper rings (stages 4/5)
  are worse. BM/BN/BK are locked at 64/128/64 by the stage copy/scale logic
  (64-byte stage, two k32 blocks per stage, BM*BK==kThreads*16, BN*2==kThreads).
  
  Change made: `kDefaultPrefetch` 4 -> 8 in `src/kernels/moe_a8w4.cu`; the
  prefetch hint is bitwise-preserving (no computation change), so no quality
  regression expected. `build-release/dgpp-serve` rebuilt with the new default
  (sha256 `c6f11edee11d01d9928d722fa3a39c4f301029af9d5b5161c12ac7a50ca82a99`,
  distinct from the published campaign binary `c913b0cc…`). The sweep ran
  against synthetic codes/scales; confirm the end-to-end prefill gain on real
  8K/32K prompts with the campaign prefill phase (the published baseline was
  taken with prefetch=4). Expected: down is the dominant routed-expert GEMM,
  so ~+5–9 % on the expert term at 8K/32K prefill.
  .hpp declares a8w8 tile-list params; .cu launchers recovered to forward them
  (+6/-4), tree compiles and links.
- **3b. Dense FP8** (`src/kernels/fp8_gemm.cu`): per-shape rate vs
  cuBLASLt's measured 196–221 TFLOP/s; remove the `fp8_dequant_blocks`
  fallback calls (6,931 per trace). Expected up to -5 %.
- **3c. GR fusion** (`src/kernels/qwen_gr.cu`): `combine_norm` 6.0 %,
  `mix_finish` 3.3 %, `combine_dots` 2.0 % — fuse into epilogues.
- **3d. QSA indexer + GDN** (`qsa_index_score` quadratic cold work;
  `gdn_chunk.cu` prep at 1 block/SM): ~20 % combined.

Gate per step: kernel microbench -> prefill probe (trust 8K/32K; 2K is
+/-15 %) -> eval gate before keeping.

## Phase 4 — Decode levers (re-ranked by the Phase 2 profile)

- **4a. Expert GEMM bandwidth** (`moe_slot_gate_up_swiglu`,
  `moe_slot_down`): 105 GB/s effective vs ~200 GB/s reachable on the same
  bytes. `kPair` (row_dots_pair, halves gate+up DRAM reads) was tested in
  `src/kernels/moe.cu` and reverted to default-OFF (`DGPP_MOE_PAIR=1` forces
  it): end-to-end at c=8 it ran ~121-127 ms/step vs ~101-112 ms/step off —
  register pressure (~96 vs ~56) halved blocks-per-SM and negated the DRAM
  win. Remaining approaches: increase `kBatch`/chunks-in-flight, warp-per-row
  shape variants, or staging multiple activation rows (kRows>1) to reuse
  activations across experts. Biggest single item (~-4.7 ms/pass, +16 %).
- **4b. Prefetch/residency policy** (`l2_prefetch`): 161 launches/pass,
  19.4 % of summed kernel time. **`l2_prefetch: false` set in template —
  ~10-15 % faster at c=8 (107 vs 124 ms/step).** The prefetcher competes
  with consumer kernels for DRAM bandwidth — its 19.4 % overhead outweighs
  the L2 hit benefit for this model.
- **4c. MTP depth A/B (1/2/3) + `mtp_schedule`**: **`mtp_depth: 2` set in
  template — ~30% better per-step latency at c=8 (87 vs 124 ms/step;
  similar tok/s).** Depth 2 accepts p2~40-45% vs depth 3's p3~22-24%;
  fewer draft tokens per pass means shorter steps. `mtp_schedule` A/B
  tested: ~80 ms/step at c=8 (~8% better than depth 2 alone), tok/s
  unchanged (~153). Kept off by default (marginal, adds complexity). Fewer passes shrink every term above.
- **4d. PLE gather + sampling**: `scale_gemv` 2.0 ms/pass and `head_screen` 1.7 ms/pass.
  The `scale_gemv` launch is the LM head's GEMV form (n = vocab 248320, k = hidden 2048) —
  the PLE's own rows are gathers, not this launch. `fp8_head: mma` A/B: **+7.5 % engine
  decode at c=8 (205-208 vs 191-193 tok/s, 78-79 vs 84-86 ms/pass), c=1 unchanged; eval
  gate equal within ±1 problem, transcript byte-identical — adopted in the templates.**
- **4e. Dual-grid scales** (+0.01 GiB): the compact 128x128 `sf` grid the decode GEMV reads
  (rs = cs = 7) beside the 32x32 grid the a8w8 prefill reads. Bitwise (same values, same
  positions); +2.7 % engine decode at c=8 (187.1 -> 192.6 tok/s, 88 -> 85 ms/pass), +1.9 %
  at c=1. See the status table and "Published rows".

## Phase 5 — Structural (deferred decision)

NVFP4/INT4 expert checkpoint halves the dominant C4 term (expert union
~13–18 GB/step; C4 only buys 1.77x today). Needs a converted checkpoint and
a full quality gate.

## Combined results (end-to-end, c=8, Qwen4-35B-A3B-FP8, w1)

| Config | ms/step | tok/s | vs original |
|---|---|---|---|
| Original (depth 3, prefetch on) | ~124 | ~145 | baseline |
| depth 2, prefetch on | ~87 | ~155 | -30% ms/step |
| depth 2, prefetch off | ~87 | ~154 | -30% ms/step |
| + mtp_schedule | ~80 | ~153 | -35% ms/step |
| + fp8_head mma | ~83 | ~153 | -33% ms/step |
| depth 2 + prefetch off + fp8_head mma + dual-grid (shipped) | **76–79** | **187–263** engine, by class | published row set `67c0e74b` |

Best: **mtp_depth 2 + l2_prefetch false + fp8_head mma + dual-grid scales** —
78–79 ms/step on the dev config (76 ms/step in the published campaign's
stat lines), 187–263 engine tok/s at c=8 by class.

Template (`deploy/cluster_qwen4-35b-a3b_fp8_w1.example.json`) now ships with `mtp_depth: 2`, `l2_prefetch: false`, `fp8_head: "mma"` and the two prefill levers.

## Remaining work (rank order)

1. **3c. GR fusion** — TESTED, NOT BENEFICIAL for prefill. Kernel changes made \
   (2D grid support in gr_act_up_mix_kernel, gr_norm_down_kernel; removed rows>8 \
   checks; single launch instead of host-side row chunking) but layers.cpp keeps \
   unfused path for prefill. Finding: custom GEMV kernel doesn't reuse weights \
   across row chunks like cuBLASLt, causing 3x prefill slowdown (1.0 vs 0.33 ms/tok). \
   Fusion works for decode (small rows, weight reloading amortized). Kernel changes \
   retained for future use. Not beneficial for prefill — skip.
2. **3b. Dense FP8 weight caching** — CLOSED UNSCHEDULED (measured 2026-12-09): \
   `fp8_dequant_blocks` is 0.7 % of the prefill trace (7,170 launches, 210 ms of 35.3 s); \
   the matrices that repeat are the attention projections (grids 4096 / 8192 / 5120 blocks \
   = 8192x2048 / 16384x2048 / 10240x2048), so caching them costs 2.4-6 GiB of BF16 for \
   at most 0.2-0.6 % of prefill.
3. **4a remaining** — CLOSED (analysed 2026-12-09): the slots already run in expert order, \
   so an expert two slot rows share is read once (the rest hits L2). At c=8 the 128 slot \
   rows draw ~57 distinct experts of 256, so the whole kRows>1 sharing ceiling is ~11 % of \
   the expert time (≈1.5 ms/pass) and nothing at c=1; the slot kernel's 105 GB/s is the \
   2 MB-page streaming limit, not the row batching.
   - **kBatch sweep done** (`src/kernels/gemv_common.cuh`): kBatch=8 → kBatch=4 \
     gives ~20% at c=8 (~184 vs ~154 tok/s) and within noise at c=1 (~75 vs ~75 tok/s). \
     kBatch=2 tested: ~87 tok/s at c=1 but ~159 tok/s at c=8 (worse). kBatch=4 is the \
     sweet spot. **Applied: kBatch=4.**
   - **Remaining**: kRows>1 staging (reuse activations across weight rows, halve \
     weight reads end-to-end).
4. **4e. Dual-grid scales** — DONE 2026-12-09 (see the status table): compact 128x128 \
   grid for the decode GEMV, 32x32 for prefill, decode bitwise unchanged, +2.7 % at c=8.
5. **4d. `fp8_head: mma`** — DONE 2026-12-09: +7.5 % engine decode at c=8 (the head's \
   GEMV→streaming form), c=1 unchanged, eval gate within ±1 problem, transcript \
   byte-identical. In both templates.

## Completed this session

- **Phase 3d GDN** (`src/kernels/gdn_chunk.cu`): idle warps in diagonal-block T inversion now spin on `__syncwarp` instead of idling; validated end-to-end (no crash). Removing tb init loop caused cudaMemsetAsync crash — reverted.
- **Phase 4e dual-grid scales** (2026-12-09, `loaders/fp8_ue8m0.hpp`,
  `models/qwen/loader.cpp`, `models/quant_matrix.hpp`, `models/moe.hpp`,
  `kernels/moe.cu`): `requant_matrix` also writes the per-128-block sf to a
  compact grid; `QuantMatrix::scales_compact` -> `MoeExpertView::scales_compact`
  -> `resolve_slot_matrix` returns it with rs = cs = 7 for the decode GEMV
  (a8w8 prefill keeps the 32x32 grid). +0.01 GiB resident. A/B in one binary
  (same boot, same prompts, `DGPP_MOE_DUAL_GRID=0` vs default): c=8 engine
  decode 187.1/187.2 -> 192.6/190.9 tok/s, 88 -> 85 ms/pass; c=1 74.3 ->
  75.1-76.0 tok/s. The 200-token greedy transcript is byte-identical (modulo
  ids/timings) — the lever is bitwise. New gate:
  `fp8_ue8m0_compact_grid_is_the_expanded_grid_subsampled` (partial edge
  blocks, 1 and 3 threads). `loader_format` bit 32 rejects older images.
  - Lowered `stripe_first` threshold from 98,304 pools (~393K tokens, dead code at 8K-32K) to 2+ stripes / 32+ rows, enabling L2 row reuse at realistic contexts
  - `index_tail_seed_kernel`: 4 tokens per block instead of 1 (grid = ceil(tokens/4))
  - `index_compress_write_kernel`: 4 pools per block instead of 1 ([4][dim] smem layout), updated launch grid/smem
  - **qsa_prefill_bench validation**: 8K ctx ~3.20→2.37 ms (26% faster, 0 mismatches), 32K ctx ~3.23→2.45 ms (24% faster, 0 mismatches)
- **Phase 3d GDN** (`src/kernels/gdn_chunk.cu`): idle warps in diagonal-block T inversion now spin on `__syncwarp` instead of idling; validated end-to-end (no crash). Removing tb init loop caused cudaMemsetAsync crash — reverted.
- Binary rebuilt: `316bce7f76e036c69672bf6003165f616cfae2d4a70aa0d1bb66be48d7e91834`

## Rules

- Every not-bitwise lever: eval gate + transcript smoke before keeping.
- Published rows only on an idle fabric with source revision and binary
  hash; dev A/B stays labelled as such.
- Trust 8K/32K deltas; 2K needs repeats within the boot.
- Chunk policy and PLE prestage stay closed.

## Addendum — DFlash2 drafter world (2026-12-09)

The DFlash2 drafter gained causal-layer support (`is_causal` /
`dflash_config.causal` parse into `DFlash2Config::block_causal`; the Qwen3
block forward passes the flag to the split-key block attention, the kernels
and decode-attention runs fast path already served DSpark), so
`incoai/Qwen4-35B-A3B-DFlash2` (and the RadixArk original, identical
config) loads behind this target. Campaign
`serve_campaign.py run --config deploy/cluster_qwen4-35b-a3b_fp8_w1.example.json
--mode 'dflash2=--dflash-model incoai/Qwen4-35B-A3B-DFlash2 --draft-head screen
--mtp-schedule' --phases serving,transcripts` at revision `903fb8a4`-line
(patch `36b681bc`, binary `d8b77cc6…`), record dir
`/tmp/opencode/qwen4_dflash2c` (untracked): `ok: true`,
`opstreams_match: true` on the shipped and the dflash2 boots; plan 70.64 GiB
(43.5 GiB headroom), drafter weights 0.74 GiB + five K/V planes in the
shared pool. C1 wall tok/s, dflash2 vs shipped MTP depth 2: prose 50.3 vs
70.0, chat 52.9 vs 68.5, code 70.4 vs 84.1, json 79.9 vs 96.7, math 86.2 vs
84.6 — the drafter is level on math and 6–25 % behind on the text classes at
C1; the mode boot runs the C1 sweep only (the `--mode` contract), so a full
row set for the drafter world is not yet published.
