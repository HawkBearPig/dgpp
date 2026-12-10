# Qwen4-35B-A3B on dgpp — architecture study and port record (2026-12-04)

> The checkpoint is [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)
> (public since 2026-12-04); the architecture reference is transformers'
> `qwen4_moe` implementation (merged 2026-12-03, `e5f7ee3`), the same
> text stack the engine already serves as Qwen3.8-Flash-Next.

Status: **implemented, not yet validated on the weights.** The config parse,
architecture detection, serve-family wiring, tokenizer/template fallback,
unit fixtures and the deployment template are landed on branch
`qwen4-35b-a3b`. The numerical gates (loader, forward vs reference, TP
parity, MTP, vision) wait for the checkpoint to finish downloading. No
performance numbers are claimed here; the model card follows the first
measured row set.

This page combines the architecture study with the dated port record. The
tensor census below is derived from `config.json` and the shard headers; the
exact per-class byte table is `tools/checkpoint_audit.py`'s output once the
snapshot is complete (`docs/checkpoint_budget_qwen4_35b_a3b.md`).

## 0. Summary

Qwen4-35B-A3B is Qwen3.8-Flash-Next's architecture at a different scale: the
same gated-residual (hyper-connection) hyper stack, the same Gated DeltaNet
and Qwen Sparse Attention mix, the same sigmoid output gate, the same PLE
n-gram table, the same MTP draft layer and the same FP8 storage recipe. What
changes is the geometry and two knobs the engine already reads from the
config rather than assuming:

| | Qwen3.8-Flash-Next | Qwen4-35B-A3B |
|---|---|---|
| layers | 48 (36 GDN + 12 QSA) | 40 (30 GDN + 10 QSA) |
| hidden | 2560 | 2048 |
| hyper width / low rank | 10240 / 320 | 8192 / 256 |
| attention | 24 q / 2 kv × 256 | 16 q / 2 kv × 256 |
| GDN | 16 key / 48 value × 128 | 16 key / 32 value × 128 |
| indexer | 4 × 128, top-512 | 4 × 128, top-512 |
| experts | 512, top-10, 640 wide | 256, top-8, 512 wide |
| PLE table | 20 M base, 320 M rows × 160 | 10 M base, 160 M rows × 128 |
| vocab | 248320 | 248320 |
| native context | 262144 | 1048576 |

The 35B count is mostly storage: 40 × 256 experts × 3 × 512 × 2048 is
32.2 GB of e4m3 expert weights, and the n-gram table is another 20.5 GB.
The decode step reads the sparse slice (top-8 of 256 per layer, ~60 MB of
experts per token across 40 layers) plus the shared stack; the table rides
the PLE gather.

Deployment worlds: one Spark plans 79.58 GiB for a 1,048,576-token bf16
K/V pool (34.86 GiB of the node's 115.5 GiB left over; 68.75 GiB with
`--kv-dtype fp8`), measured 2026-12-04 with `--memory-plan` on the
release's own config — 36.12 GiB of weights resident and the 20.5 GB n-gram
table mmap'ed from the checkpoint. The pool is one shared seat: a single
request may take all 1 048 576 tokens, smaller requests share the same
pool under the eight request slots (32 decode rows at MTP depth 3). The
TP=2 target (`deploy/cluster_qwen4-35b-a3b_fp8_w2.example.json`)
splits the experts and the 2 kv heads (one per rank) and carries the same
1M-token pool at 61.10 GiB a rank with 53.47 GiB left over (measured on a
`nodes` copy of the template, 2026-12-04). TP=4 is possible — 16 q heads give
4 per rank, the 2 kv heads cannot split further, and the loader already
replicates a kv head across the rank pair (the Flash-Next geometry). The
templates carry `model_alias: Qwen4-35B-A3B`: that alias is the name
`/v1/models` advertises and the name every request must send
([configuration](configuration.md#deployment-and-endpoint)).

## 1. The checkpoint

- `architectures: ["Qwen4MoeForConditionalGeneration"]`, `model_type:
  qwen4_moe`, text type `qwen4_moe_text`, `transformers_version 5.26.0.dev0`.
- 40 decoder layers, `full_attention_interval 4` (`full_attention` on the
  1-indexed layers 4, 8, …, 40; the other 30 are GDN), a 1-layer MTP block
  whose layer is `full_attention`, and PLE on 1-indexed layer 2 (index 1, a
  GDN layer).
- GDN: `linear_key_head_dim 128`, `linear_value_head_dim 128`,
  `linear_conv_kernel_dim 4`, 16 key / 32 value heads, `output_gate_type
  sigmoid` (the reference computes the norm's gate with silu when
  `hidden_act` says so; this checkpoint says sigmoid, the engine's path).
- QSA: 16 q heads, 2 kv heads, `head_dim 256`, `partial_rotary_factor 0.25`
  (rotary 64), mRoPE `[11, 11, 10]` interleaved, `rope_theta 1e7`, indexer
  4 q heads × 128, `indexer_kv_heads 1`, budget 2048 compressed tokens,
  compress ratio 4 — byte for byte the Flash-Next indexer shape the kernels
  implement.
- MoE: 256 routed experts, top-8, `moe_intermediate_size 512`, a 512-wide
  shared expert with its sigmoid gate, `norm_topk_prob` absent (the engine's
  default true).
- Hyper-connections: `hc_count 4`, `hc_lowrank 256`; the mixer is the
  model-level one, `use_combine` false.
- PLE: `ple_embed_dim 2048`, `ngram_size 3`, `heads_per_ngram 8` → 16 heads
  of 128, `ngram_vocab_size_base 10000000`, `make_ngram_vocab_size_divisible_by
  512`, `split_ngram_parts 128`. The primes, offsets, padded row count
  (160,003,584) and hash multipliers re-derive exactly from the config
  (pinned by the unit test).
- MTP: `mtp_num_hidden_layers 1`, `hybrid: true` (both `fc_embedding` and
  `fc_hidden` plus their pre-norms), `mtp_use_dedicated_embeddings false`.
  The engine's draft block already implements the hybrid form.
- Vision: the same Qwen3-VL-style tower as Flash-Next — 27 blocks × 1152,
  16 heads, patch 16 / temporal 2 / merge 2, 2304 positions, no deepstack,
  `out_hidden_size 2048` (equal to the text hidden).
- Native context 1,048,576; `max_position_embeddings` is served as parsed,
  `engine.rope_scaling` remains off unless an operator asks for the YaRN
  ramp.

### Quantization

`quant_method fp8`, `activation_scheme dynamic`, block `[128, 128]`,
`modules_to_convert` = the n-gram table only, `modules_to_not_convert` = 809
module names (everything except the routed experts and the table). So the
stored forms are exactly Flash-Next's: routed experts e4m3 with 128×128
scales, the n-gram table e4m3 with one scale, everything else BF16. One
difference the loader already tolerates: this release writes the expert
`weight_scale_inv` as F32 (Flash-Next's is BF16).

### Tensor census (derived)

| class | tensors | ≈ bytes |
|---|---:|---:|
| routed experts (40 × 256 × 3), e4m3 + scales | 61 440 | 32.2 GB |
| n-gram table (128 shards + scale) | 129 | 20.5 GB |
| PLE layer projections + conv | 6 | 0.03 GB |
| GDN projections + conv (30 layers) | 270 | 2.0 GB |
| QSA projections + indexer (10 layers) | 90 | 0.5 GB |
| GR sites (80) + mixer | 324 | 0.7 GB |
| shared experts + routers (40 layers) | 200 | 0.3 GB |
| embed + lm head | 2 | 2.0 GB |
| MTP block | 1 565 | 0.9 GB |
| vision tower | 333 | 0.8 GB |

The published totals are 60.2 GB in 33 shards and 64,361 tensors.

### Tokenizer and template

Qwen4 ships a tiktoken-based tokenizer (`tokenization_qwen4.py`,
`encoding_qwen4.py`) over the same BPE vocabulary as Qwen3.5, plus a
`tokenizer-compat/` directory with the HF `tokenizer.json` and the Jinja
template "for ecosystems that still rely on Jinja chat templates". The
checkpoint has no top-level `tokenizer.json` or `chat_template.jinja`, so
`serve_openai` now falls back to `tokenizer-compat/<name>`
(`checkpoint_text_asset`). The template uses only macros, `tojson` and
`raise_exception`, which the engine's interpreter supports. The reference
encoder's `reasoning_effort` parameter is a serving-surface feature, not a
model requirement; the compat template exposes the same markers.

## 2. What the engine reuses, and the deltas

Nothing in the text stack is new. The port is:

1. **Detection** (`src/loaders/architecture.{hpp,cpp}`): `ModelArchitecture::
   Qwen4Moe`, matched on `Qwen4Moe*` / `qwen4_moe`, named `qwen4_moe`.
2. **Config** (`src/models/qwen/config.cpp`): accept `qwen4_moe_text` as the
   second model type of the one Qwen4 text stack. Every other field already
   parsed; no shape is assumed beyond the kernel contracts (hidden multiple
   of 8, 128-wide GDN heads, 128-wide indexer, ≤4 index heads).
3. **Serve** (`apps/dgpp_serve.cpp`): `QwenFamily` carries its architecture
   name; the engine levers that are Qwen4-stack capabilities (fp8 head,
   rope scaling, fp8 K/V, mixed prefill attention, dense weights, MTP expert
   format, n-gram table residency) accept either family through
   `qwen4_family()`; the vision frontend is selected for both; the
   tokenizer/template fallback above.
4. **Tools** (`apps/qwen_load_check.cpp`, `qwen_forward_check.cpp`,
   `serving_head_check.cpp`): accept the new architecture, so the same gates
   run on this checkpoint.
5. **Audit** (`tools/checkpoint_audit.py`): the Qwen path is generic over
   `text_config`; it now labels the report and the artifacts for this
   checkpoint.
6. **Tests** (`tests/unit/qwen4_moe_config_json.hpp`,
   `tests/unit/qwen_config_test.cpp`): the release config, its n-gram
   geometry, the vision width rule and the detection.

Shape facts that fall out of the geometry rather than being configured:
`local_kv_heads` at W=2 is 1 and at W=4 the two kv heads pair ranks
(4 q heads each); GDN value/key ratio 2 is accepted by the recurrence
kernel; the expert width 512 splits into 128-aligned slices at W=4 (unlike
Flash-Next's 640); a 1M-token bf16 pool costs 22.7 KB/token at W=1
(11.3 KB/rank at W=2) including the compressed index keys and the rings —
both templates carry the whole 1 048 576-token pool, world 1 with the
n-gram table mmap'ed and world 2 resident.

## 3. Validation plan (as the checkpoint lands)

1. `unit_tests` — config, geometry, detection, vision width (landed).
2. `qwen_load_check --model Qwen/Qwen4-35B-A3B-FP8 --world 2 --rank R` on
   each node: binding completeness, resident bytes vs the formula, n-gram
   table slice, replicated digest equal across ranks.
3. `qwen_forward_check` with `tools/qwen_reference_dump.py` run against the
   same checkpoint: full forward, then chunk invariance (the same prompt at
   two chunk sizes), then the MTP draft's tokens against the plain decode.
4. Vision: `qwen_vision_reference.py` on a fixed image.
5. Only then: the benchmark row set per `docs/benchmarks.md` (decode by
   concurrency, cold prefill, the labelled wall-rate table) and the model
   card.

## 4. Port record

- 2026-12-04 — checkpoint public; architecture reference merged the day
  before. Branch `qwen4-35b-a3b` from
  `refactor/neutralize-shared-glm-names-issue-201` (`df1b74cf`): enum and
  detection, config model type, serve family name and capability helper,
  tokenizer-compat fallback, app gates, audit labels, unit fixtures, the
  two deployment templates (1 048 576-token bf16 pool, eight slots, the
  Qwen4-35B-A3B alias; w1 79.58 GiB planned, w2 61.10 GiB a rank).
  `unit_tests` green except a pre-existing snapshot-drift case in the QAD
  binding test; `dgpp-serve` builds in both `build-ci` and a clean Release
  `build-release`.
- 2026-12-07 — review fixes on the same branch: `sort` and `dictsort` flip
  the comparison under `reverse` instead of reversing the result, so equal
  keys keep their input order (Python's stable `sorted`); `sort` folds
  string case unless `case_sensitive` is set and follows dotted attributes,
  refusing a multi-attribute key it cannot order; `dict.get` returns None
  (not Undefined) for a missing key, matching Jinja's `is none` and
  `|default` behavior. The routed-expert block scale is accepted as BF16 or
  F32 by the binding and by `tools/checkpoint_audit.py` (the loader widens
  either onto its F32 grid), so a revision that flips the storage dtype
  boots and audits. `checkpoint_text_asset` moved to
  `src/serve/checkpoint_asset.hpp` and is unit-tested, with tests for the
  comment lexer, `sort`, `dict.get`, the F32-scale flag and the relaxed
  binding; `deploy/README.md`'s node figure now reads the plan's 115.5 GiB.
- 2026-12-09 — performance plan
  ([qwen4_35b_a3b_perf_plan.md](qwen4_35b_a3b_perf_plan.md)): the FP8
  expert prefill levers (`prefill_fp8_experts`,
  `prefill_bf16_partials`), dual-grid decode scales and the mma head
  published at revision `67c0e74b` (cold prefill 0.33 ms/tok, decode
  63.8–251.8 wall tok/s by class at C1–C8, eval gates 94.5 / 98.0 / 100).
  The DFlash2 drafter gained causal-layer support (`is_causal`), so
  `incoai/Qwen4-35B-A3B-DFlash2` drafts behind this target; its C1
  campaign recorded in the perf plan's addendum. Forward-fixture gate:
  the `qwen_qwen4moe` chain (fixture → smoke with the UE8M0 re-encode →
  pure-python reference → dump parity) exercises the
  Qwen4MoeForConditionalGeneration detection and the loader's
  `prefill_fp8_experts` path end to end; the a8w8 block-scaled kernels
  are covered by `moe_a8w4_test` against its fp64/fp32 host reference.
  Model card:
  [model_cards/Qwen4-35B-A3B-FP8.md](model_cards/Qwen4-35B-A3B-FP8.md).
