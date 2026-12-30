# GLM-5.4 EXL3 on four Sparks

**Current selection policy** — Score reasoning, answers with reasoning
preserved, assistant output, tool calls and answers after tool results.
Keep tool payloads in context. Exclude supplied tokens, forced empty
thinking blocks and raw text from selection. Earlier observation cutoffs
in this experiment log are historical and superseded. Use
`projection_report.py DIRECTORY --diagnostics` to inspect excluded panels.
Never pool overlapping panels. Release still requires separate validation.


**Release hold.** The original candidate failed the tool-observation
and agentic quality review. The commands below reproduce the original
experiments. Read [the audit](#release-hold-after-the-first-full-fit),
[the revised checks](#revised-calibration-and-reference-checks),
and [the observation threshold](#observation-threshold) before using these tools for a new fit.

## Scope

The research driver in [tools/glm54](../../tools/glm54) measures text inference
from [GLM-5.4 BF16](https://huggingface.co/zai-org/GLM-5.4-BF16/tree/a546af7b525aac32187222e5fcff6a67ed960a08).
The target includes the vision weights at source precision. These experiments
exercise the text backbone only. Layer 78 is the optional MTP model and is
excluded. No serving support or throughput measurement is implied.

## Weight and cache budgets

Run `python budget.py` from a scratch directory containing the pinned snapshot
under `bf16/`. The script checks every tensor name and byte extent against
the index and totals the weights. There are 75 × 256 routed experts with three
6,144 × 2,048 matrices each. One additional bit across those weights costs
84.375 GiB. The fused gate/up and separate down encodings use 36,872 bytes
per expert above the trellis payload. This puts fixed payload at 36.53 GiB
including EXL3 scales and all native tensors except MTP. Uniform 4-bit
experts bring the total to 374.03 GiB before file headers.

The original table uses ideal sharding. For the updated full-context estimate,
see [the rank budget](#rank-budget-with-replicated-weights).

For capacity planning allow 108 GiB per node for balanced weights and cache,
then subtract another 1 GiB cluster-wide for packing slack. The remaining
roughly 15 GiB per node must cover the OS, any weight replication, alignment,
graphs, activation and communication scratch, and other runtime costs.
Assume four slots, four-way sharding of both cache components, and no draft.

| Total tokens | BF16 KV GiB/rank | BF16 pack limit GiB | Routed bpw | FP8 KV GiB/rank | FP8 pack limit GiB | Routed bpw |
|---:|---:|---:|---:|---:|---:|---:|
| 1,048,576 | 23.25 | 337.98 | 3.57 | 13.81 | 375.77 | 4.02 |
| 786,432 | 17.44 | 361.24 | 3.85 | 10.36 | 389.58 | 4.18 |
| 524,288 | 11.63 | 384.49 | 4.12 | 6.91 | 403.38 | 4.35 |
| 262,144 | 5.82 | 407.74 | 4.40 | 3.45 | 417.19 | 4.51 |
| 131,072 | 2.91 | 419.36 | 4.54 | 1.73 | 424.09 | 4.59 |
| 65,536 | 1.46 | 425.17 | 4.61 | 0.87 | 427.54 | 4.63 |

The cache stores 78 first-pass latent rows and 21 index keys per token.
Each latent holds 512 values plus 64 BF16 rotary values. Each index key has
128 BF16 values. The FP8 experiment uses E4M3 for the 512 latents with one
FP32 scale per group of 128. A second traversal of layers 26–53 reads
the first pass's sparse positions and latent rows, plus its own 128-token
sliding window. The budget includes that window for every slot. A million
tokens of storage does not establish accuracy on million-token prompts.
All capacity estimates require a future dgpp implementation and validation.

## Reproducing the experiments

Use a B300 with the PyTorch 2.8.0 CUDA 12.8 image. Install
[Transformers with GLM loop support](https://github.com/huggingface/transformers/pull/52355)
at revision `253bd4a79290501c0b8872347e2ce5a15a237566` and
[exllamav3](https://github.com/turboderp-org/exllamav3/tree/b1adc573f4bd0a64d440de05f3122d172334e348)
at `b1adc573f4bd0a64d440de05f3122d172334e348`. Build the extension
with `TORCH_CUDA_ARCH_LIST=10.0`. Run in a fresh scratch directory, with
the Python scripts and sources.json copied there. Keep data, logs, weights
and reports outside the checkout.

The [original Ergo method](https://github.com/HawkBearPig/ergo-exl3)
and [released v2 report](https://huggingface.co/HawkBearPig/Ergo-EXL3-3.08bpw-v2/blob/4e6532c07de6f25e4cf09ac5fd71e66265c87825/quantization_report.json)
provide the starting point. The private research iteration named v3 is the
source of the released v2 calibration mix. The archive argument below is
the root containing review_20261211 and v3_20261212. It is required for
the original calibration rows. The public report alone cannot recover them.

```sh
python calibration.py "$ERGO_ARCHIVE" bf16/tokenizer.json cal.pt
python fetch.py
python panels.py
python verify.py
python model.py
python compare.py
python capture.py
python codec.py
python pilot.py 3
python pilot.py 26
python pilot.py 53
python pilot.py 77 --experts 256
```

The conversion checks both source hashes and the combined 5,898,240-token
hash. It decodes the original 720 short rows, 720 cleaned short rows and
360 long rows, translates role markers, reasoning delimiters and complete
tool calls, then retokenizes with GLM. Each window starts at the original
row boundary. Short tails continue from the next calibration row of the
same length, wrapping within the panel. Longer rows are truncated. This
preserves the source selection and number of positions. It changes the
token distribution and can duplicate some text at window boundaries.

The NVIDIA slices downloaded by fetch.py supply independent evaluation
windows. Only the dev and test entries of panels.pt are used. The training windows come exclusively from cal.pt. Exclude windows that share
any 48-token run with the converted calibration data. Do not use the test
set to choose a recipe. The pilots fit a seeded subset of 64 short and
16 long calibration windows. The development subset for expert tests takes
one eligible window per category and length.

## Interpretation

The reference uses the pinned Transformers attention, normalization, gating
and rotary operations. The driver processes one physical layer at a time,
replays both loop passes with separate damping gates and accumulates expert
contributions in expert order. The smoke check compares all four initial
layers to the Transformers decoder on a 256-token input.

Compare identical prefixes with the complete 154,880-token vocabulary.
Report mean forward KL in nats, top-1 agreement with BF16 and perplexity on
the supplied next tokens, excluding transitions across window boundaries.
Intervals resample whole windows with replacement. The cache comparison
rounds the normalized latents through FP8 before expansion at every layer.
It isolates numerical error with BF16 weights and does not simulate a
particular serving kernel.

Expert fitting uses route weights to the power 1.5 and a 1% prior. Down
projections see decoded SwiGLU outputs and a half-strength regularized
correction for gate/up error. GLM has no Ergo post-expert RMS normalization.
The first and last loop layers pool the two passes. Local error is the
square root of summed squared router-weighted output error divided by
summed squared router-weighted BF16 output energy. Final-layer interventions
change all 256 experts in layer 77 and keep the preceding network at BF16.
Mixed widths rank experts by reduction in fitting-set output error. Neither
local RMS nor single-layer KL predicts full-pack KL by simple addition.

## Development results from December 23, 2026

All measurements below are offline teacher-forced comparisons on one B300.
These are two separate interventions. Neither is a score for a finished pack.

### Routed expert sensitivity

The fit used 262,144 positions drawn from the verified converted Ergo corpus.
The development comparison used a separate 102,400 positions. The two
loop layers pool first- and second-pass routes. Each of the first three
rows uses 16 randomly selected experts at that layer, paired across widths.

| Physical layer | Experts | 3-bit relative RMS | 4-bit | 5-bit |
|---|---:|---:|---:|---:|
| 3 | 16 | 5.21% | 2.54% | 1.31% |
| 26 | 16 | 18.10% | 9.21% | 4.71% |
| 53 | 16 | 18.81% | 9.58% | 4.90% |
| 77 | 256 | 10.92% | 5.53% | 2.85% |

### Last-layer prediction test

Only layer 77's routed experts changed. All preceding layers and the
cache used BF16. The score covers 102,380 predictions in 20 windows.
BF16 perplexity was 4.706392. Each width applies to all three expert
projections. The allocation columns count experts in 3/4/5-bit order.

| Mean routed bits | Allocation | KL | Top-1 agreement | Perplexity |
|---:|---:|---:|---:|---:|
| 3.000 | 256/0/0 | 0.00087610 | 98.321% | 4.710296 |
| 3.547 | 116/140/0 | 0.00048685 | 98.925% | 4.708174 |
| 3.547 | 132/108/16 | 0.00056274 | 98.682% | 4.708329 |
| 4.000 | 0/256/0 | 0.00036130 | 99.062% | 4.707710 |
| 4.000 | 68/120/68 | 0.00036082 | 99.053% | 4.706999 |
| 4.375 | 0/160/96 | 0.00027233 | 99.188% | 4.707045 |
| 4.375 | 39/82/135 | 0.00027415 | 99.258% | 4.706510 |
| 5.000 | 0/0/256 | 0.00019503 | 99.395% | 4.706943 |

At 4 bits the mixed plan reduced local relative RMS from 5.53% to 5.11%.
Mean KL changed by −0.13% with a paired 95% interval of −10.32% to
+13.46%. Ten fewer top choices matched BF16. On this evidence the
three-width selector has no clear advantage at the same budget.
Moving from the 116/140/0 allocation to uniform 4-bit reduced KL by
25.79% (19.14% to 32.57%) and recovered 141 matches.

The three-width plans minimize router-weighted calibration output SSE under
an exact total width constraint via dynamic programming. The two-width
plans choose the largest calibration reductions per added bit. Run
`python paired.py` for the paired intervals with 5,000 resamples. Run
`python check_pack.py` to reconstruct the mixed 4-bit layer and check every
weight. Its combined file occupied 5,250,188,624 bytes. Each of 768 saved
expert encodings reproduced its pre-save decoded values. The optional
Ergo accelerator handled 3- and 4-bit tiles. Its layer 77 checks matched
the library on 1,317,888 sampled tiles. Five-bit tiles used the library.

### Cache-only comparison

The first pass uses random contiguous windows from GLM-formatted sessions.
In 57 windows, 239,559 predictions gave 0.274530 KL, 91.536% top-1 agreement,
and perplexity 4.650832 versus 4.637639 with BF16. The 2,048-token subset
gave 0.218084 KL and 91.658% agreement. The 8,192-token subset gave
0.300627 and 91.479%. Search and software engineering contributed 92.34%
of total KL on 18.80% of positions. Some windows began in the middle of
tool responses. Both BF16 and FP8 had perplexity above 200 in some cases.

Run `python anchor.py` for a second view starting at the original GLM
conversation header in each of the same 57 sessions. This changes the
scored text. It does not isolate the causal effect of a header. Run
`python unique.py` to exclude positions in repeated 48-token spans
against calibration, reserve and earlier conversation starts while
retaining all prompt tokens as context.

Conversation starts increased all-token KL to 0.88750 and reduced
agreement to 80.94%. Removing repeated spans left 217,723 positions
with KL 0.86663 and 82.97% agreement. Prompt and observation tokens
dominate these two results. They measure distribution shifts at positions
where the assistant would not normally be asked to generate.

After inspecting those results, we added an exploratory assistant-only
breakdown. Run `python roles.py` after the conversation-start run.
A target must follow an assistant role marker and precede the next role
boundary. Include thinking and tool-call delimiters. Exclude repeated
48-token spans using the same filter as above. The 50 windows with
eligible targets are weighted by prediction count. The 95% interval for
assistant KL is 0.00431–0.00638 nats. These are BF16 weights throughout.

| Scored targets | Positions | KL | Top-1 agreement | BF16 PPL | FP8 latent PPL |
|---|---:|---:|---:|---:|---:|
| Assistant, all | 150,993 | 0.005256 | 97.475% | 2.31576 | 2.31897 |
| In 2,048-token rows | 47,742 | 0.007388 | 96.894% | 2.62654 | 2.63255 |
| In 8,192-token rows | 103,251 | 0.004271 | 97.744% | 2.18477 | 2.18689 |
| At offsets 2,048 and later | 82,074 | 0.003649 | 97.924% | 2.10861 | 2.11027 |
| Reasoning | 134,675 | 0.005180 | 97.484% | 2.34838 | 2.35162 |
| Response text | 13,418 | 0.006109 | 97.153% | 2.17638 | 2.17797 |
| Tool calls | 2,900 | 0.004867 | 98.552% | 1.61189 | 1.61960 |

The subsets by depth overlap the subsets by content. Only 16 windows
contributed tool-call targets. Token agreement cannot establish complete
call success. Role-aware analysis of the original random windows is
available through `python rescore.py`, which recreates the positions in
the uncropped conversations and checks that the original token IDs match.

On random windows the assistant-only comparison covers 170,835 targets.
The cache KL was 0.007182, top-1 agreement 97.388%, and perplexity 2.36408
versus BF16 2.36442. The 2,048-token rows gave KL 0.010236 and 96.709%
agreement. The 8,192-token rows gave KL 0.005382 and 97.788% agreement.
The two context lengths use different sessions.

### Last-layer assistant predictions

The same role filter applied before cropping gives 73,233 targets on the
20-window expert panel, with BF16 perplexity 2.232869. No weight was
refitted for this analysis.

| Mean routed bits | Allocation 3/4/5 | KL | Top-1 agreement | Perplexity |
|---:|---:|---:|---:|---:|
| 3.000 | 256/0/0 | 0.00062970 | 99.123% | 2.233617 |
| 3.547 | 116/140/0 | 0.00043289 | 99.357% | 2.233332 |
| 3.547 | 132/108/16 | 0.00043758 | 99.340% | 2.233376 |
| 4.000 | 0/256/0 | 0.00029745 | 99.521% | 2.233347 |
| 4.000 | 68/120/68 | 0.00032655 | 99.491% | 2.232858 |
| 4.375 | 0/160/96 | 0.00023032 | 99.637% | 2.233161 |
| 4.375 | 39/82/135 | 0.00025432 | 99.614% | 2.232932 |
| 5.000 | 0/0/256 | 0.00016682 | 99.727% | 2.233048 |

Relative to the 116/140/0 recipe, 4-bit uniform reduced assistant KL by
31.29% (paired 95% interval 24.85% to 37.18%) and recovered 120 matches.
At the 4-bit budget the three-width plan increased KL by 9.78% (interval
−4.60% to +25.79%) and lost 22 matches. Per-expert widths remain useful
for intermediate budgets. With these measurements, 4-bit uniform is the
first control for a full build. That historical estimate assumed ideal
sharding and omitted the cost of replicating native projections.

## Candidate build and validation

Run the scripts from the scratch directory with the pinned BF16 snapshot.
The candidate writer keeps native tensors under the original names. It
stores each expert's fused gate/up and separate down in input-by-output
orientation using the EXL3 trellis, suh, svh and mul1 fields. The format is
experimental. An unmodified Transformers or dgpp loader cannot serve it.

```sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Historical build only. This recipe failed quality review.
python pack.py baseline4 --legacy-calibration --limit 4
python pack.py baseline4 --legacy-calibration
# Evaluation now requires the revised calibration overlap manifest and roles.
python build_roles.py
python evaluate.py baseline4 --split dev
```

The first command writes the top tensors and physical layers 0–3. The
second replays completed layers and continues. Use a fresh folder for
a different recipe. Supply `--widths file.json` to both commands for a
custom assignment. Use physical layer numbers 3 through 77 as JSON keys.
Each value is an ordered array of 256 width pairs, first gate/up and then
down. Supported widths here are 2.5, 3, 3.5, 4 and 5. Layers 26–53 have one assignment
shared by both cycles. The full driver supplements the sequential
first-pass stream with BF16 second-pass inputs from 256 short and 64 long
calibration rows. This approximation needs a full-model comparison.
Keep the same scratch directory for an interrupted build and preserve
its saved calibration input. The evaluation checks file digests and the
native text tables before decoding. Use the test split only after fixing
the recipe on development data. Report joint weight-and-cache results
separately from the exploratory controls.

## Release hold after the first full fit

Both candidates use a defective tool-response conversion. The archived
calibration input contains 1,051 observation markers and zero opening or
closing tool-response markers. All 53 observation markers in the retained
development panel have the expected opening marker. Run
`python preflight.py cal.pt --dev panels.pt --keep keep.pt` before fitting.
The original conversion fails this check. Keep it for reproducibility only.
A replacement must render complete tool interactions using GLM's template,
check truncated edges, retain the original source selection, and regenerate
the calibration hashes and overlap exclusions.

With weight precision as the only experimental change, the 4-bit checkpoint
scored 0.009084 KL and 96.997% agreement across 170,835 assistant targets.
The 1,735 agentic software engineering targets in that set gave 0.051431 KL
and 94.352% agreement. All five software engineering windows began inside
tool observations. Four included assistant targets. The other 68,724
non-assistant predictions across the full panel gave 0.979227 KL and
76.068% agreement. These results block release.

An independent CPU projection of the saved hidden states gave 0.97927 KL
on non-assistant text. Small numerical differences from the original GPU
projection remain. The following diagnostic uses labels assigned before
cropping and excludes each window's first target.

| Target | Count | Approximate KL | Top-1 agreement |
|---|---:|---:|---:|
| Tool observations | 49,693 | 1.33823 | 69.28% |
| User text | 18,871 | 0.04124 | 93.86% |
| Role boundaries | 137 | 0.13967 | 86.13% |
| System text | 23 | 0.05564 | 82.61% |

The observation set contains 12,761 positions above one nat of KL and
655 top-choice disagreements where BF16 assigned its top choice at least
90% probability. On the agentic software engineering subset, the first
16 assistant targets per turn averaged 0.0720 KL. Later targets at
positions 17–64 averaged 0.0429 KL. These measurements cannot attribute
the error to a single cause or establish free-generation quality.

Before another full fit, validate the reference against an independent
BF16 forward on complete dialogues. Score identical positions with and
without their original prefixes. Compare old and corrected calibration
on the same layers and examples, tracking routing changes and downstream
assistant predictions. Require full-model evidence on independent complete
sessions and tool-call behavior before reconsidering publication.

## Revised calibration and reference checks

Use a new calibration filename. The original scripts pin the rejected
input and assume fixed-length rows. Keep those historical files separate.
The following commands assume that the pinned snapshot is in `bf16`, the
original development split is present, and the scripts are on the path
as described above. Create the audit directory first.

```sh
python native_calibration.py "$ERGO_ARCHIVE" bf16 audit/native-v2.pt
python check_calibration.py "$ERGO_ARCHIVE" bf16 audit/native-v2.pt
python preflight.py audit/native-v2.pt --dev panels.pt --keep keep.pt
python check_overlap.py audit/native-v2.pt --out audit/common-v2.json
python control.py 51 50 47 56 --output audit/control.json
python control.py 49 43 --output audit/long-control.json
```

The converter verifies the original Ergo token hashes. It extracts the
tool schemas, parses calls and responses, and renders the pinned GLM
chat template. The validation script checks the same parsed messages
with Transformers' native tokenizer. That comparison tests rendering.
The parser is shared, so a parsing error could affect both. The parser
tests cover partial turns and consecutive tool outputs.

Exactly 56 source rows at zero-based indices 664–719 match uniform
random draws over the 262,144-entry Ergo vocabulary with PyTorch seed 0.
Retokenizing their decoded strings had inflated this panel to 228,557
positions in the first variable-length draft. Regenerating the same
56 × 2,048 draws using the 154,856 valid GLM token IDs restores the
114,688-position distributional control. Only these proven random rows
are exempt from chat marker checks.

| Source | Rows | GLM positions including random rows |
|---|---:|---:|
| Original and cleaned short panels | 1,440 | 2,768,551 |
| Long panel | 360 | 2,790,923 |
| Total | 1,800 | 5,559,474 |

There are 984 chat, 760 plain-text and 56 random rows. All 949
observation markers are followed by tool-response openers. The template
groups consecutive responses, giving 1,049 response openers. The 75
responses and 269 reasoning spans cut by source boundaries remain open.
The conversion drops 23 incomplete calls and seven incomplete role or
assistant prefixes. It neither fills from neighboring rows nor truncates
to the old token budget. These differences change calibration coverage.
The panel hashes below include a four-byte little-endian length before
each row of little-endian 32-bit token IDs.

- Short panel `d17a70ef7e84c7c268e88ff5b3fa4a35a38ca5a54c1d770bdc4d1455bf732701`
- Long panel `88b97ee5fd6e9d2381b7fd760c8e65ab64c9bb197f2e358813284e6e62ff3f25`

Applying the original 48-token exclusion to both calibration versions
leaves 56 development and 103 holdout windows in common. Preserve this
intersection for paired comparisons. Earlier results on 57 development
windows have a different denominator. The holdout remains unscored.

### BF16 control

The native Transformers text model executes its own forward, causal
masking, routing, expert accumulation and loop logic. The diagnostic
materializes source weights one layer at a time, using a separate
implementation to assemble the individual gate, up and down matrices.
The native and research paths share the pinned Transformers attention
implementation and the source checkpoint. This limits what agreement
can establish.

The four 2,048-token and two 8,192-token windows above produced
bit-identical final hidden states and zero disagreements across 24,570
predictions. The longer windows exercise sparse selection beyond 2,048
positions. Neither test establishes equivalence for arbitrary lengths
or validates the quantized weights.

### Same targets with and without original conversation history

```sh
python prefixes.py audit
python matched.py audit
python compare_context.py audit baseline4
```

The first script verifies the seeded development windows against the
stored panel and extracts their original conversation starts. The second
takes the last eligible tool result and subsequent complete assistant
turn within the first 8,192 tokens of each search, agentic software
engineering and tool-calling session. It requires both observation and
assistant positions in the last 2,048 tokens before the next role marker.
Exclude targets in 48-token spans shared with either calibration, the
reserved panel or an earlier probe. Preserve all such text as context.
Thirteen of fourteen development sessions qualified. One tool session
did not have an eligible transition. Each example ends immediately before
the next role marker. Original prefix lengths ranged from 3,379 to 7,872.

The final script checks BF16 control results, runs BF16 and the rejected
4-bit pack on both prefixes, and verifies the selected target IDs and
counts before scoring. Perplexity refers to the exact supplied tokens.
The subset rows below overlap the totals.

| Text | Prefix | Targets | KL | Agreement | BF16 PPL | EXL3 PPL |
|---|---|---:|---:|---:|---:|---:|
| Assistant after tool | Original | 5,633 | 0.004049 | 97.67% | 2.6570 | 2.6625 |
| Assistant after tool | Last 2,048 | 5,633 | 0.011886 | 96.80% | 3.2259 | 3.2170 |
| Agentic software engineering assistant | Original | 157 | 0.014034 | 99.36% | 2.3376 | 2.3299 |
| Agentic software engineering assistant | Last 2,048 | 157 | 0.046663 | 95.54% | 2.9992 | 2.9009 |
| Tool observation | Original | 12,224 | 3.975647 | 36.20% | 18,042.21 | 17,197.85 |
| Tool observation | Last 2,048 | 12,224 | 1.657335 | 61.92% | 164.52 | 166.23 |
| Agentic software engineering observation | Original | 4,170 | 3.809751 | 35.56% | 17,219.73 | 16,246.43 |
| Agentic software engineering observation | Last 2,048 | 4,170 | 3.140655 | 34.48% | 4,189.48 | 4,346.80 |

Cropping changes both the context and position indices. This probe cannot
isolate the mechanism. Extreme BF16 observation perplexity calls for a
separate check of model behavior on externally supplied text. The large
weight-induced divergence remains unexplained. The four software
engineering assistant turns give only 157 targets, and one turn has
higher KL with the original prefix. Avoid drawing a task-level conclusion
from these rows. No measurements here involve a refit on corrected data.

Before committing to another build, test the incoming states, routing and
output errors for a fixed subset of experts on old and corrected rows
with the same downstream probes. Include an unmodified BF16 control,
intact tool exchanges, response accuracy, call boundaries, and whether
the assistant uses the returned values correctly. A new full fit needs
a length-aware driver. Caching both square masks for every distinct
candidate length would exhaust GPU memory. Reuse a bounded set of masks
or construct them on demand. Preserve all evaluation exclusions.

### Error amplification and expert selection

These diagnostics reuse the 13 matched development examples, their
original prefixes and the rejected 4-bit checkpoint. They require a
fresh trace directory and about 230 GiB of scratch space for intermediate
tensors. The source and serialized weights stay unchanged. Use the
original script versions on the Python path when reproducing the old
evaluation, with the updated stream module for the trace hook.

```sh
python recheck.py
python check_experts.py
python trace_error.py
python split_router.py
python router_summary.py audit
```

Recomputing forward KL with a double-precision log softmax, PyTorch's
KL loss and the original head gave 3.975646 for observations and 0.004049
for assistant targets. The code checks input IDs, the final role markers,
the target offset and equality of the original and saved vocabulary
matrices. Removing special token targets left 12,202 observation positions
with KL 3.980565. A separate check sampled four experts at each of eight
physical layers. The minimum cosine similarity of 64 decoded matrices to
their BF16 originals was 0.9964. On one single-row random input per matrix,
the largest relative output difference between the direct EXL3 kernel
and the BF16 reconstruction was 0.00190 or less. No claim of full kernel
equivalence follows from that sample.

For the next table, compare against the unmodified BF16 text model.
The perturbed BF16 experiment moves every routed down-projection weight
of physical layer 3 by one representable BF16 step in a randomly chosen
direction, once. Relative Frobenius error on that bank was 0.574%.
All other layers retain the original BF16 weights. The forced-expert
interventions read the unmodified model's selected expert IDs for each
token and layer visit. The first recomputes normalized mixture weights
from the 4-bit stream's router logits for those IDs. The second copies
both the IDs and the mixture weights. Both require the BF16 reference
trajectory. All unmodified replay branches reproduced their prior final
hidden states bit for bit.

| Comparison against BF16 | Observation KL | Top-1 | Assistant KL | Top-1 |
|---|---:|---:|---:|---:|
| BF16 with perturbation in layer 3 only | 3.741143 | 38.12% | 0.002593 | 98.05% |
| 4-bit as fitted | 3.975647 | 36.20% | 0.004049 | 97.67% |
| 4-bit with BF16 expert IDs | 0.546932 | 75.10% | 0.001713 | 98.49% |
| 4-bit with BF16 expert IDs and weights | 0.322653 | 80.13% | 0.001561 | 98.54% |

With only BF16 expert IDs supplied, mean KL improved in all 13 windows
for both roles. Reductions were 86.24% for observations (paired 95%
interval 85.28–87.31%) and 57.69% for assistant text (53.85–65.49%).
Supplying the mixture weights too gave 91.88% and 61.43% reductions.
The intervals resample whole windows 10,000 times with seed 54 and retain
token weighting. These are intervention effects on this small development
sample. They cannot partition causes into independent shares.

The overlap metric counts the fraction of the original eight expert IDs
still selected, regardless of order. For each target at position t,
measure the hidden state and routing at position t−1. This includes
all preceding context in the forward pass.

| Physical layer, visit | Perturbed BF16 observation | Perturbed BF16 assistant | 4-bit observation | 4-bit assistant |
|---|---:|---:|---:|---:|
| 3 | 100% | 100% | 100% | 100% |
| 20 | 94.45% | 93.86% | 92.59% | 92.04% |
| 53, first | 71.92% | 92.07% | 69.63% | 90.67% |
| 53, second | 54.24% | 92.63% | 52.23% | 91.58% |
| 77 | 43.84% | 93.53% | 41.91% | 92.42% |

A separate sensitivity test uses **the unchanged 4-bit model as its
own reference**. After physical layer 3, change one randomly selected
residual component out of 6,144 by one adjacent BF16 value at every
position, including the preceding context. The average initial relative
vector change was 0.0000448. At output, observation KL was 3.746644
with 38.11% agreement. Assistant KL was 0.002674 with 98.08% agreement.
This is one seed and one injection site. The outputs differ even though
the weights are identical. The results implicate amplification through
routing and leave open other mechanisms including sparse attention and
shared implementation errors. A useful follow-up is to test precision
allocation against downstream routing agreement and actual use of tool
results. The holdout and release remain closed.

## Observation threshold

The limit is **0.05 nats** for the token-weighted mean full-vocabulary
KL(BF16 || candidate) on tool observations. Score the two development
panels separately. The 13 intact conversation prefixes overlap with the
56 retained windows, of which 18 have observation targets. Report assistant
and software engineering results independently. A passing development
mean allows further investigation. Release also requires a feasible
implementation, independent held-out scoring and tool-use checks.

### Which routed layers can change?

Hold the dense layers, attention, shared experts and routers at source
precision. Replace the routed experts from the specified physical layer
through layer 77 with the existing 4-bit encodings. Layers 26–53 are
visited twice, with the same weights on both visits. All results here
use the original fit. The revised calibration has **not** been fitted.

| First 4-bit layer | Weight GiB | Original-prefix observation KL | Top-1 agreement | Worst window mean KL | Assistant KL |
|---:|---:|---:|---:|---:|---:|
| 3 | 374.03 | 3.975647 | 36.20% | 5.59489 | 0.004049 |
| 26 | 684.33 | 3.245883 | 41.71% | 4.84650 | 0.003495 |
| 34 | 792.26 | 2.069298 | 50.77% | 3.09860 | 0.003083 |
| 42 | 900.19 | 1.208561 | 60.53% | 1.84129 | 0.002681 |
| 50 | 1,008.12 | 0.667066 | 68.75% | 0.99675 | 0.002142 |
| 54 | 1,062.08 | 0.084728 | 85.47% | 0.15653 | 0.001570 |
| 58 | 1,116.05 | 0.066371 | 86.97% | 0.11790 | 0.001392 |
| 62 | 1,170.01 | 0.049797 | 89.01% | 0.09004 | 0.001106 |
| 66 | 1,223.97 | 0.034092 | 90.55% | 0.06131 | 0.000921 |
| 70 | 1,277.94 | 0.018569 | 93.53% | 0.03103 | 0.000716 |
| 74 | 1,331.90 | 0.005086 | 96.47% | 0.00986 | 0.000536 |
| 77 | 1,372.38 | 0.000494 | 98.81% | 0.00104 | 0.000281 |

The lowest-weight tested suffix below the limit starts at 62. Its 95%
window bootstrap interval spans 0.03696–0.06480. Starting at 66 gives
0.02564–0.04411. These are exploratory intervals on 13 sessions. The
sweep reuses exact BF16 prefix states and reconstructs attention indices
where required. The layer 70 case also ran independently from token IDs
by streaming weights from disk. Its final states matched the replay
bit for bit across all 311,417 input positions.

No tested allocation meets both the limit and the four-node budget.
The sampled observation predictions used 19,162 of 19,200 routed experts.
Even selecting by frequency with advance knowledge of these exact routes,
375.77 GiB would fit 1,508 BF16 experts with all remaining experts at
3 bits, covering 25.72% of route selections. This measures coverage only.
A few experts could still have disproportionate influence on final logits.

For the layer 70 case, a static residency simulation using the most
frequent BF16 experts in all 79,993 intact-prefix positions leaves
27.75 GiB of expert reads per token across the cluster at 375.77 GiB,
or 24.89 GiB at 431 GiB. This assumes sequential batch-one access without
dynamic reuse. No storage throughput or serving performance was measured.

### Paired end-to-end development results

Both runs started from identical token IDs in the same batch as the
reference. The intact-prefix 4-bit output also reproduced the earlier
79,993 hidden vectors exactly. PPL is reported in BF16, uniform 4-bit,
then layer 70 hybrid order. Top-1 is agreement with BF16.

| Panel and role | Targets | Uniform KL | Uniform top-1 | Hybrid KL | Hybrid top-1 | PPL |
|---|---:|---:|---:|---:|---:|---|
| Broad observation | 41,882 | 1.404714 | 67.60% | 0.007930 | 96.17% | 71.639 / 71.495 / 71.509 |
| Broad assistant | 170,469 | 0.009058 | 96.95% | 0.000758 | 99.04% | 2.3632 / 2.3626 / 2.3632 |
| Broad agentic SWE assistant | 1,369 | 0.055609 | 93.79% | 0.002743 | 98.83% | 3.2517 / 3.2590 / 3.2338 |
| Intact observation | 12,224 | 3.975647 | 36.20% | 0.018569 | 93.53% | 18,042 / 17,198 / 17,844 |
| Intact assistant | 5,633 | 0.004049 | 97.67% | 0.000716 | 98.97% | 2.6570 / 2.6625 / 2.6591 |
| Intact agentic SWE assistant | 157 | 0.014034 | 99.36% | 0.000595 | 99.36% | 2.3376 / 2.3299 / 2.3405 |

The hybrid's 95% bootstrap intervals for mean observation KL were
0.00475–0.01094 on the broad panel and 0.01432–0.02334 on intact
prefixes. Worst window means were 0.01883 and 0.03103 respectively.
The similar broad observation perplexities mask very different predicted
distributions. External tool output is supplied as input during serving.
Assess whether a model uses it correctly in subsequent actions separately.

### Controlling the BF16 comparison

Changing the forward batch while keeping the same common text changed
231,155 of 231,424 hidden vectors. BF16 compared to itself across those
groupings scored 0.189216 observation KL and 0.001651 assistant KL.
Discard the initial 0.19109 observation comparison for the layer 70
candidate. Recompute directly on the same ordered batch. Subtracting a
BF16 discrepancy from a candidate KL would have no justification.

The revised evaluator records ordered sequence lengths and token IDs,
rejects unknown layouts and verifies the calibration digest and retained
window hashes. Run `build_roles.py` after generating the overlap manifest.
It labels the complete chat before cropping and checks the existing
assistant boundaries. `evaluate.py` now writes a separate observation
report and exits with an error above the threshold. Use a fresh reference
for each compute configuration. Legacy filtered references are unsuitable
for candidate scoring.

For diagnostic reproduction, use `suffix.py`, `loop_suffix.py` and
`suffix_report.py` after the matched-prefix trace. Run
`streamed_hybrid.py 70` first, then `broad_suffix.py` for the full BF16
reference and short suffix comparisons. Run `streamed_hybrid.py 3` for
the uniform control. Use `quality_report.py audit` for a paired summary,
`expert_budget.py` for route coverage and `offload.py` for static residency.
Keep raw outputs outside version control.

### Isolating loop gate arithmetic

In `gate_ablation.py`, start both BF16 arms at the same recorded first
cycle output before blending, preserving all first-cycle attention banks.
In the intervention, pad the normalized input to the linear projection
of each loop gate from 79,993 to 491,520 rows and discard the added rows
before sigmoid. All other computation uses the original shapes. The first
gate changed on 15,835 positions. Recompute the full second visit and
remaining layers in both arms. The unchanged arm reproduced every BF16
final hidden vector exactly.

| Intact targets | Count | KL | 95% window bootstrap | Top-1 agreement |
|---|---:|---:|---:|---:|
| Observation | 12,224 | 0.462954 | 0.34582–0.56452 | 74.30% |
| Assistant | 5,633 | 0.001084 | 0.00095–0.00153 | 98.79% |

This isolates a sufficient source of divergence on intact prefixes. It
does not apportion the earlier broad-panel discrepancy between kernels
or explain the uniform pack's failure with matching batches. A future
runtime should compare identical weights across its own batch shapes
before attributing any discrepancy to serialization or quantization.

### Next controlled experiment

The original builder selects 256 short and 64 long rows with seed 54
and captures BF16 second-visit MLP inputs. For layers 26–53, it appends
those inputs to the sequential first-visit inputs before routing in
`ExpertFit`. The second visit in the actual pack can receive different
states and routes. The historical builder also reused an existing
second-visit capture based on file presence. Never carry that capture
over to a changed calibration or recipe.

To test the contribution of each visit, hold 54–77 at 4 bits and the
prefix through 49 at BF16. Independently select BF16 or 4-bit experts
on each visit to 50–53. Preserve each arm's own first-cycle states,
indices, attention banks and gates. Require both endpoint arms to
reproduce the existing means of 0.084728 and 0.667066 within numerical
tolerance before interpreting the two intermediate arms. Measure route
overlap, loop output drift, observation and agentic assistant metrics.
Even the BF16 endpoint misses 0.05. This experiment isolates a mechanism
and cannot by itself qualify a pack. Require evidence of an improvement
at equal byte cost before proceeding to a new full fit.

## Comparison with published EXL3 packs

The following audit uses the publishers' tensor metadata and code. It
does not independently score their weights. The [Xylolabs comparison](https://huggingface.co/Xylolabs/GLM-5.4-EXL3-3.0bpw/blob/fa2dbbb402a3be95346390d67f971b97f7e54b76/BENCHMARKS.md)
uses the same BF16 checkpoint revision as our teacher, with a separate
PyTorch implementation. The reply sets contain 24 and 19 windows of
GGUF-generated text, scoring the last 512 tokens of each window.
These samples differ from our role-specific panels.

| Publisher | Indexed GiB | Routed bpw | Mean KL replies A / B | Top-1 A | Mean KL chat | Mean KL WikiText-2 |
|---|---:|---:|---:|---:|---:|---:|
| [Xylolabs](https://huggingface.co/Xylolabs/GLM-5.4-EXL3-3.0bpw/tree/fa2dbbb402a3be95346390d67f971b97f7e54b76) | 268.54 | 2.9844 | 0.0460 / 0.0405 | 94.19% | 0.3034 | 0.1323 |
| [0xSero](https://huggingface.co/0xSero/GLM-5.4-EXL3-3.05bpw/tree/f99267befb7740a07a126f79c249891a5ccaed76) | 274.49 | 2.9844 | 0.0530 / 0.0541 | 94.20% | 0.3597 | 0.1597 |
| [cfkydev](https://huggingface.co/cfkydev/GLM-5.4-EXL3-2.25bpw-DGX-Spark/tree/76b2e48acbcd984416a332a839e04a1b28aae933) | 198.64 | 2.1867 | 0.1035 / 0.0943 | 91.54% | 0.4682 | 0.2530 |

Indexed GiB uses the shard index total. Xylolabs includes text only,
0xSero includes vision and MTP, and cfkydev includes vision. Xylolabs
and cfkydev start from BF16. 0xSero starts from MXFP8. The latter's
[separate evaluation](https://huggingface.co/0xSero/GLM-5.4-EXL3-3.05bpw/blob/f99267befb7740a07a126f79c249891a5ccaed76/README.md)
scores 27,577 assistant positions at stride four against MXFP8. Its
0.0129 median accompanies a 0.3248 mean, 86.07% top-1 and perplexity
5.3061 to 5.5395. It also reports mean KL 0.2177 on one unquantized
cross-implementation example. That comparison changes arithmetic and
runtime together. None of these results establishes tool-observation KL.

### What the files establish

Save each repository's quantization_config.json and model.safetensors.index.json
with the author name and a hyphen prepended. Run `peer_inventory.py DIR`.
For each of 57,600 routed projections per model it checks indexed tensor
names and computes bits from declared trellis bytes. This excludes scales,
other tensors and MTP. It does not check shard contents.

* Xylolabs and [0xSero](https://huggingface.co/0xSero/GLM-5.4-EXL3-3.05bpw/blob/f99267befb7740a07a126f79c249891a5ccaed76/recipe.yaml)
  use identical gate/up/down widths of 3/3/3.5 on layers 26–53 and
  72–77, and 2.5/2.5/3.5 elsewhere. Their 8-bit output heads and separate
  projection encodings also differ from our native head and fused gate/up.
  Different teachers and calibration prevent a causal recipe comparison.
* cfkydev uses 2.5/2.5/2.5 on the repeated layers and 2/2/2 elsewhere
  with a 6-bit head. All three use uniform widths across the 256 experts
  within any one layer. Their respective calibration dimensions are
  384 × 2,048, 534 × 4,096 and 200 × 2,048. Column limits are not
  actual token counts.
* [Xylolabs code](https://github.com/XylolabsInc/exllamav3/blob/497da54f675b6aba4a3a30a0d455cef43dab3c9c/exllamav3/architecture/glm_loop.py#L258-L299)
  and [cfkydev code](https://huggingface.co/cfkydev/GLM-5.4-EXL3-2.25bpw-DGX-Spark/blob/76b2e48acbcd984416a332a839e04a1b28aae933/patches/glm_loop.py)
  use FP32 for gate normalization, projection, sigmoid and residual
  blending. Both conversion schedules capture on visit one and fit on
  visit two. Neither schedule demonstrates calibration with the completed
  quantized first visit. Our fit already includes affinity weighting and
  data from both visits, with different sampling and fit timing.

### Experiments at equal payload

First isolate gate arithmetic on fixed weights. Compare the existing
BF16 path, FP32 projection only, and full FP32 gate and blend. Pin the
normalization epsilon explicitly, then separately test the fork defaults.
Keep the original BF16 teacher fixed for acceptance. Also measure each
arithmetic path against itself across batch sizes and compare the pack
to BF16 under identical arithmetic to diagnose implementation effects.
Record routing overlap and both role means, including agentic SWE.

Use `peer_plans.py SCORES 355` or `peer_plans.py SCORES 400` for integer
width controls. Supply the same complete within-layer rankings from
corrected calibration to every arm. Incomplete historical scores cannot
supply those rankings. The optional switches are independent.

| Routed budget | No switches | --loop | --down | --loop --down |
|---|---|---|---|---|
| 3.55 | 10,560 experts at 4 bits, rest 3 | Prioritize all 7,168 loop experts for 4 bits | Down 4, gate/up 4 on 6,240 experts and 3 elsewhere | Assign the 6,240 gate/up upgrades inside the loop |
| 4.00 | Uniform 4 | Move 3,584 loop experts to 5 and 3,584 outer experts to 3 | Down 5, gate/up 4 on 9,600 experts and 3 elsewhere | Assign the first 7,168 gate/up upgrades inside the loop |

These are unscored experimental allocations using our existing integer
format. The packer stores the same auxiliary bytes per expert in all
arms. Start with small matched interventions using the revised Ergo
calibration and both loop visits. Require downstream evidence before
spending on a full conversion. The 0.05-nat observation gate stands.

## Rank budget with replicated weights

The target is four Sparks with **1,048,576 aggregate cache positions**,
including the option of a single full-length sequence. Allow 108 GiB per
rank for weights and cache, with an additional 0.25 GiB reserved inside
that amount. Remaining physical memory must cover the OS and runtime.
These are capacity estimates for a proposed implementation.

Run `spark_plan.py --baseline baseline4` against the original unmodified
layer files to read tensor sizes. The proposal distributes 64 experts per
layer per rank by expert ID modulo four. It shards vision, vocabulary,
dense and shared FFNs, attention output and both B projections. It
replicates the two A projections, indexer, router and normalization weights
and keeps loop gate parameters in FP32. The original native tensors total
38,514,456,068 bytes, of which 35,367,467,008 bytes are sharded. Every
rank stores 3,146,964,480 other native bytes plus 49,160 bytes of FP32
gate parameters. This adds about 8.79 GiB across the cluster relative
to ideal sharding.

The cache requires 13.807 GiB per rank with four-way sequence sharding,
tightly packed FP8 latent values, separate scale arrays, BF16 rotary
and index keys and four 128-token sliding windows per repeated layer.
Page tables, alignment, transient buffers and allocator fragmentation
need separate verification. In particular, padding each 656-byte latent
row to 768 bytes would cost another 2.13 GiB per rank. Replicating vision
instead of sharding it costs another 0.92 GiB per rank.

| Width plan | Routed bpw | Payload GiB | Resident weights per rank GiB | With cache per rank GiB | Margin to 107.75 GiB |
|---|---:|---:|---:|---:|---:|
| Xylolabs routed widths | 2.9844 | 288.34 | 74.28 | 88.09 | +19.66 |
| Compact | 3.8178 | 358.65 | 91.86 | 105.67 | +2.08 |
| Balanced | 3.8933 | 365.03 | 93.46 | 107.26 | +0.49 |
| Xylolabs plus one bit | 3.9844 | 372.72 | 95.38 | 109.18 | −1.43 |
| Uniform four | 4.0000 | 374.03 | 95.71 | 109.51 | −1.76 |

All variants retain the original native tensors, including vision, and
omit MTP. Only the routed widths follow Xylolabs. Layers 26–53 and 72–77
are the protected group. In the compact plan these layers use 4/4/4 and
the others use 3.5/3.5/4. The balanced plan increases the down projection
to 5 bits for half the protected experts. Each protected layer has exactly
32 such experts per rank. The installed EXL3 encoder lacks a 4.5-bit CUDA
instance. The 4/5 mix gives the same aggregate size with different errors.

Use `spark_plan.py --widths balanced` to generate the unranked sizing
control. For a ranked plan, supply `--gains` with 256 calibration SSE
reductions per protected layer, measuring 4-bit down error minus 5-bit
down error with a fixed gate/up encoding. The unranked control alternates
within each rank. No complete calibrated ranking has been generated.

## FP32 loop experiments

The research driver supports native arithmetic, PyTorch FP32 and an
experimental Triton FP32 scalar gate. In the FP32 paths the input is
promoted before RMS normalization, projection and sigmoid. Blend each
residual in FP32 before rounding once back to BF16. Use epsilon
1.1920928955078125e-7, verified against native normalization on the pod.
The diagnostic called `fp32-fixed-eps` explicitly tests BF16 epsilon
0.0078125. It changes the normalization function and is excluded from
claims about the effect of arithmetic precision.

Run `gate_stability.py` with the saved BF16 trace to vary the input row
count while holding the gate inputs and pre-blend outputs fixed. Test
each visit independently, recovering the second input with the original
BF16 first gate. For sizes 1 and 8 this uses the first 2,048 positions.
For 2,048, 32,768 and 491,520 it uses all 79,993 positions. The last
test adds zero rows and discards them after the gate.

| Changed residual components at 491,520 rows | First visit | Second visit |
|---|---:|---:|
| Native | 80,784,139 | 10,125,109 |
| PyTorch FP32 | 21,398 | 2,929 |
| One Triton program per row | 0 | 0 |

The fixed per-row kernel produced identical gates and blends across all
tested shapes on both visits. Its maximum scalar deviation from PyTorch
FP32 was 1.20e-7 or less. The B300 test used Triton 3.4.0 with
`TRITON_PTXAS_PATH` pointing to the CUDA 12.9.86 assembler because the
bundled assembler lacked SM103a support. This tests gate arithmetic on
one GPU. Other kernels can still change the end-to-end trajectory.

The updated `pack.py` defaults to the revised native Ergo calibration
checked against the overlap manifest and PyTorch FP32. It keys
second-visit captures by calibration digest, loop arithmetic and sample
seed. The `--loop-math fp32-row` option selects the experimental kernel
for both visits. `evaluate.py` keeps the BF16 teacher fixed and supports
an override to isolate candidate arithmetic. A full revised conversion
and serving validation remain outstanding.

### Downstream precision results

Run `precision_replay.py` on the intact development prefixes, followed
by `precision_report.py audit`. The source arm reuses BF16 states up to
the first blend. The existing 4-bit arm rebuilds its own prefix and
attention banks. Unchanged arithmetic reproduced the original final
states exactly for each weight set. PyTorch FP32 changes both visits,
including normalization, linear projection, sigmoid and residual blend.
The Triton stability test above is separate.

| Weights and arithmetic | Reference | Observation KL | Observation top-1 | Assistant KL | Assistant top-1 | Assistant PPL |
|---|---|---:|---:|---:|---:|---:|
| BF16 native | BF16 native | 0 | 100% | 0 | 100% | 2.65695 |
| BF16 FP32 loop | BF16 native | 0.495353 | 73.59% | 0.000995 | 98.97% | 2.65806 |
| Original 4-bit native | BF16 native | 3.975647 | 36.20% | 0.004049 | 97.67% | 2.66247 |
| Original 4-bit FP32 loop | BF16 native | 3.965658 | 36.00% | 0.004114 | 97.69% | 2.66209 |
| Original 4-bit FP32 loop | BF16 FP32 loop | 3.971353 | 35.81% | 0.004006 | 97.78% | 2.66209 |

There are 12,224 observation and 5,633 assistant targets in 13 prefixes.
The paired 95% window bootstrap interval for the change in 4-bit
observation KL against native BF16 is −0.03841 to +0.01339. The mean
change of −0.00999 does not establish improvement. Worst window mean
observation KL increased from 5.59489 to 5.61403. Agentic SWE observation
KL moved from 3.80975 to 3.81144. Agentic SWE assistant KL moved from
0.01403 to 0.01237 on only 157 targets. Promoting only the projection
and casting back before sigmoid reproduced the native scores for both
weight sets. Full FP32 remains a stability experiment. Changing the
reference cannot satisfy the original observation target.

### Projection pilot with corrected calibration

The pilot uses 40 short and eight long rows selected with seed 54 from
the revised Ergo calibration (135,401 tokens). It fits eight sampled
experts per layer. Score the routed output of each expert separately
on intact development prefixes. Multiply outputs and errors by the
BF16 route coefficient and report the square root of summed squared
error divided by summed squared reference output. This local metric
does not include cancellation between experts, changed routing,
downstream layers or final logits. It cannot predict final KL.

For layer 3 run `xy_pilot.py` with each of `--panel base`,
`--panel outer` and `--panel promote`. Verify the serialized payload
sizes and decode every expert before scoring. The two mixed rows select
four of eight upgrades by the reduction in calibration SSE. The sample
is too small to enforce rank quotas. The development scores use 2,357
observation routes and 1,361 assistant routes.

| Gate/up | Down | Observation relative RMS | Assistant relative RMS |
|---:|---:|---:|---:|
| 2.5 | 3.5 | 5.66% | 5.95% |
| 3 | 3.5 | 4.77% | 4.91% |
| 4 | 3 | 5.44% | 5.28% |
| 3.5 | 4 | 3.38% | 3.46% |
| 4 | 4 | 3.05% | 3.03% |
| 3.5 | 5 | 2.55% | 2.70% |
| 3.5 | 4/5 | 2.76% | 2.94% |
| 4 | 4/5 | 2.31% | 2.42% |
| 4 | 5 | 2.06% | 2.14% |

At equal cost, 3.5/3.5/4 beat 4/4/3 and 3.5/3.5/5 beat 4/4/4 on this
sample. The original upstream CUDA table instantiates only 1.5, 2.5 and
3.5 fractional encoding. An isolated 4.5 specialization passed exact
tile pack/unpack and value checks at 1, 127, 128, 129 and 513 tiles,
plus a small reference reconstruction smoke test. The 3.5 control matched
the installed encoder and reader. No production 4.5 inference kernel
was tested. True 4.5 remains an option if its measured benefit warrants
further work.

### Shared-layer pilot

Run `loop_pilot.py` with the same 48 calibration rows, 13 development
prefixes and the per-row FP32 gate. The first 135,401 positions feed
the fit and the remaining 79,993 feed only the development measurement.
Collect post-attention normalized BF16 activations on both visits and
concatenate the two calibration slices for a shared expert fit. Sample
eight experts per layer with seed 54 plus the physical layer number.
Each width pair is encoded, saved and decoded before scoring. Only the
sampled experts change in isolation. No modified outputs propagate to
later layers in this experiment.

Observation relative RMS error by visit is shown below. The column
labels give fused gate/up width followed by down width. Mixed down
promotes four of the eight sampled experts from 4 to 5 by calibration
SSE reduction. Mixed gate/up uses 3.5 or 4 with a fixed 5-bit down,
also selecting four upgrades by calibration SSE. The two mixed columns
cost the same. The same is true of 4/4 and 3.5/5.

| Physical layer, visit | Routes | 3/3.5 | 4/4 | 3.5/5 | 4/mixed | Mixed/5 | 4/5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 26, first | 2,421 | 18.56% | 10.81% | 11.64% | 9.60% | 10.33% | 8.76% |
| 26, second | 2,163 | 17.88% | 10.37% | 11.21% | 9.47% | 10.18% | 8.40% |
| 53, first | 4,517 | 17.52% | 10.03% | 11.08% | 9.66% | 10.53% | 8.25% |
| 53, second | 4,836 | 18.25% | 10.53% | 11.61% | 10.03% | 10.88% | 8.62% |

At matched cost, preserving the 4-bit gate/up pair won all four comparisons
for both roles in the repeated layers. This reverses the 4/4 versus 3.5/5
ordering at layer 3. Assistant relative RMS on layers 26 and 53 respectively
was 7.21% and 10.86% on the first visit, 8.01% and 10.74% on the second,
with the mixed down strategy. The previous uniform control gave 8.91%,
11.25%, 9.68% and 11.49% in the same order.

The 3.8933 routed bpw allocation is a sizing and sensitivity hypothesis.
The final six layers inherit the regional split from Xylolabs and have
not been validated in this pilot. Before a full fit, test the downstream
effect on both visits of a small number of changed layers, propagating
their own histories. Keep the original teacher, the 0.05 observation
limit and the untouched holdout. There is no end-to-end KL estimate for
this proposed allocation.

## Layer 53 downstream intervention

Eight sampled experts out of 256 in physical layer 53 were re-encoded
from the joint calibration inputs above. The four encoding choices
reproduced their original calibration errors after serialization and
readback. Everything outside those eight experts stayed at BF16.
The input to their first MLP follows the last attention operation in
the first cycle. This permits exact reuse of the first-cycle attention
banks. Recompute the second visit, the final 24 layers and the output
head, carrying each variant's own activations, routing and subsequent
attention decisions. The unchanged control matched all 79,993 original
BF16 final hidden vectors bit for bit.

For reproduction run `visit_fit.py`, `visit_replay.py`,
`visit_causality.py`, `visit_split.py` and `visit_report.py audit/visit53`
in order on the same development trace. The first and second letters
identify precision on the two visits. B is BF16, U is uniform four bits,
S uses 4-bit gate/up and promotes down from 4 to 5 on the four experts
with the largest calibration SSE reduction. R promotes the other four.
A uses 5-bit down throughout and promotes gate/up from 3.5 to 4 on four
experts. X uses the Xylolabs loop widths of 3/3/3.5 on the sample only.
S, R and A have equal payload. The two visits share the same matrices
in both-visit arms. Mixed-visit arms are diagnostic interventions.

| Visits | Observation KL | Observation top-1 | Assistant KL | Assistant top-1 | Assistant PPL | SWE assistant KL |
|---|---:|---:|---:|---:|---:|---:|
| BB | 0 | 100% | 0 | 100% | 2.65695 | 0 |
| BU | 0.03149 | 91.34% | 0.000589 | 99.27% | 2.65874 | 0.001128 |
| BS | 0.03093 | 91.34% | 0.000582 | 99.18% | 2.65977 | 0.001079 |
| UB | 0.47361 | 73.37% | 0.001044 | 98.93% | 2.65576 | 0.004481 |
| SB | 0.45320 | 74.08% | 0.001057 | 98.95% | 2.65567 | 0.004330 |
| UU | 0.47292 | 73.58% | 0.001051 | 98.97% | 2.65714 | 0.004747 |
| SS | 0.45341 | 73.91% | 0.001054 | 98.83% | 2.65813 | 0.004232 |
| RR | 0.45679 | 73.91% | 0.000990 | 99.13% | 2.65641 | 0.003895 |
| AA | 0.45018 | 74.19% | 0.001053 | 98.97% | 2.65855 | 0.005012 |
| XX | 0.45589 | 73.89% | 0.001027 | 98.90% | 2.66075 | 0.003668 |

The primary comparison uses native BF16 arithmetic and the original
teacher on the same 13 intact prefixes (12,224 observation, 5,633
assistant, 157 SWE assistant targets). Paired bootstrap intervals resample
sessions 10,000 times with seed 54, aggregating token sums on each draw.

* SB exceeded BS in all 13 sessions. The mean difference was 0.42226
  nats with a 95% interval of 0.30141 to 0.52849. BS had a worst
  session mean of 0.04322. SS exceeded SB by 0.00022 on average
  (−0.00123 to 0.00217). The first visit accounts for most of the
  divergence in this intervention.
* SS minus UU was −0.01950 (−0.05236 to 0.01231). SS minus RR was
  −0.00338 (−0.02645 to 0.01833). SS minus AA was +0.00323
  (−0.01664 to 0.02018). Smaller local errors did not establish a
  downstream winner. None of the shared quantized arms met 0.05.
* With the per-row FP32 gate and blend, observation KL against native
  BF16 was 0.49839 for BB, 0.49566 for UU and 0.49869 for SS.
  Comparing to BF16 with the same FP32 path gave 0.45713 for UU and
  0.45316 for SS. This also fails the observation limit.

SB retained 99.76% of the teacher's observation route memberships at
layer 26 on the second visit. At layer 54 it retained 86.65%. At that
point mean relative hidden-state error was 14.60% for SB, 0.51% for
BS and 14.61% for SS. No final vector changed before the first possible
altered route in any session (156 positions for SB, 78 for BS).
All observation targets followed such a route somewhere in the prefix.
For SB, 4,171 observation targets had a predicting position that routed
directly to at least one of the eight experts at that visit. They scored
0.45421 KL. The remaining 8,053 scored 0.45267 and contributed 65.8%
of total observation KL. For BS the corresponding means were 0.03585
and 0.02836. These controls show propagation across positions. They
do not identify which later attention or routing operations amplify it.

Do not extrapolate these measurements into an estimate for a full pack.
The first-visit BF16 control is too expensive as a general allocation.
Before a new fit, isolate the second-cycle propagation mechanism by
replaying the first-visit intervention with one source of downstream
drift constrained at a time, including attention outputs and expert
routes. Teacher-forced internal states in such probes are diagnostic
only. Keep the memory target, release hold and untouched holdout.

## Second-cycle propagation and correction tests

Use the same eight layer-53 experts, 48 corrected Ergo calibration rows,
13 intact development prefixes and original native BF16 teacher as in
the visit split. No intermediate teacher states are required by the four
practical changes. The unmodified BF16, first-visit-only S and shared SS
controls reproduced all their previous final states exactly. No holdout
scores enter these experiments.

### How much comes from attention and routing?

Starting with the S perturbation on **visit one only**, substitute selected
BF16 internals during visit two, layers 26–53. Always use the candidate's
own residual stream, second blend and subsequent 24 layers. Attention
substitution uses the BF16 attention contribution before residual addition.
The IDs-only test recomputes candidate mixture weights on the teacher's
expert set. The coefficients-only test evaluates teacher scores on the
candidate's set and renormalizes. Full routing substitutes both IDs and
weights. These are diagnostic comparisons requiring a BF16 trajectory.

| Substitution on visit two | Observation KL | Top-1 | Worst observation window KL | Assistant KL | SWE observation KL |
|---|---:|---:|---:|---:|---:|
| None | 0.45320 | 74.08% | 0.72726 | 0.001057 | 0.33564 |
| Coefficients only | 0.38672 | 75.65% | 0.59393 | 0.000973 | 0.27263 |
| Attention outputs | 0.08359 | 87.12% | 0.15178 | 0.000677 | 0.06293 |
| Expert IDs only | 0.05141 | 88.74% | 0.07117 | 0.000679 | 0.06065 |
| Full routing | 0.05107 | 89.26% | 0.07091 | 0.000705 | 0.05950 |
| Attention and full routing | 0.03326 | 90.97% | 0.04468 | 0.000633 | 0.04222 |

Restoring IDs improved KL in all 13 observation windows, nearly matching
full routing. Restoring attention alone improved 12. Both mechanisms
interact. The changes cannot be added as independent contributions.
Only their joint substitution cleared 0.05. This does not demonstrate
a deployable solution or a full-model accuracy estimate.

### What can additional resident bytes buy?

Use SS as the control for the following tests, with the selected eight
experts quantized on **both visits**. For each expert on visit one, use
the quantized gate/up activation as input and the difference between
the BF16 and quantized expert outputs as the regression target. Multiply
both by the router coefficient. Fit a reduced-rank regression by whitening
the input covariance with ridge strength 0.02 times its mean diagonal,
then truncating the whitened cross-product. Store BF16 factors and add
their correction before route weighting on visit one only. Separately,
encode all three projections at 6 or 8 bits for the eight experts using
joint calibration, read them back and use them on both visits.

| Sampled experts | Entry relative error | Observation KL | Top-1 | Assistant KL | Assistant PPL | Paired 95% interval for observation KL change |
|---|---:|---:|---:|---:|---:|---|
| SS | 0.1224% | 0.45341 | 73.91% | 0.001054 | 2.65813 | reference |
| Rank 8 | 0.1225% | 0.46067 | 74.11% | 0.001037 | 2.65649 | −0.02041 to +0.03736 |
| Rank 16 | 0.1224% | 0.45449 | 73.61% | 0.001023 | 2.65690 | −0.02121 to +0.02128 |
| 6 bits | 0.0578% | 0.45764 | 73.58% | 0.000998 | 2.65602 | −0.02467 to +0.03721 |
| 8 bits | 0.0325% | 0.44926 | 74.53% | 0.001104 | 2.65934 | −0.03393 to +0.02688 |

Entry error is the mean per-position relative hidden-vector norm on
observation predictors after the first blend. At layer 54 it reached
14.61% for SS and 14.45% for 8 bits. All paired intervals include zero.
The 8-bit arm improved six of 13 windows. No practical change earned
a recommendation for full conversion.

Applied across all loop experts, rank 8 and rank 16 add 0.219 and
0.438 GiB per Spark respectively to the balanced plan. With the specified
cache this gives 107.48 and 107.70 GiB per Spark. Only selective 6- and
8-bit upgrades fit. For example replacing two existing 4/5 experts per
rank per loop layer with 6/6 gives 107.67 GiB, and replacing one such
expert per rank per loop layer with 8/8 gives 107.71 GiB. These are
cost illustrations. The measured arms change only eight experts in
one layer and have no measured multi-layer benefit.

### Limits of static BF16 expert protection

Count first-visit teacher routes across the 28 shared layers. Prediction
positions for tool observations used 7,157 distinct experts. Including
earlier context through each session's final observation predictor used
7,138–7,164 per session and all 7,168 collectively. With four-way expert
placement and no other changes, charge every BF16 upgrade at its cheapest
possible incremental cost. Select the most frequent experts per rank
with foreknowledge of the exact evaluation routes. These are optimistic
coverage bounds, not accuracy predictions or calibration rankings.

| Plan | Additional BF16 experts per rank | Observation route coverage | Prefix route coverage |
|---|---:|---:|---:|
| Balanced | 9 | 3.02% | 2.56% |
| Compact | 39 | 9.78% | 7.94% |

For reproduction run `prop_fit.py`, then `prop_replay.py` in the scratch
directory after the layer 53 visit experiment. Use `protection.py` with
the JSON inventory from `spark_plan.py` and `prop_report.py` on the
verified result directory. The rank tests isolate an output correction
on one visit. The next candidate objective should measure preservation
of downstream top-eight membership and attention contributions together,
with no access to teacher internals at inference. Require matched
end-to-end improvement before reserving extra storage for a correction.

## Local distillation at both loop boundaries

Use the same eight sampled layer 53 experts as SS. Four have 4-bit
gate/up and 5-bit down, four have 4-bit weights throughout. Hold their
EXL3 codes fixed. All other weights stay native. Test a multiplicative
gain per expert output channel, bounded to ±10%, and optionally a rank-8
residual from the quantized intermediate activations. Store the gain
parameters and factors in BF16. Apply them before weighting each expert.
Keep the native blend and the exact development batch shape.

Use 40 short and eight long corrected Ergo v2 calibration rows (135,401
positions). Reserve six rows for correction checkpoint selection. The
original EXL3 fit saw all 48 rows, so these six only assess the extra
correction. Just three of the training rows contain tool observations.
Use the 13 intact development conversations only for replay.

Target the frozen next attention output and the next router's biased
sigmoid scores at second-cycle layer 26 and coda layer 54. The routing
loss weights errors near the eighth-place boundary and penalizes a
margin below half the teacher gap. Count actual top-eight membership
differences separately. Normalize each loss by its training baseline,
then average objectives and visits with equal weights where applicable.

The shifted history comes from replaying the uncorrected SS first visit
through the second cycle. The local teacher uses BF16 experts on that
same history. Clean uses BF16 history for both sides. Rollout compares
the shifted candidate with the clean teacher. Each two-visit fit shares
parameters across visits and uses frozen histories during training.
There is no backpropagation through the entire second cycle. During
evaluation each candidate propagates its own states and routing choices.

| Objective and history | Best validation loss / baseline | Layer 26 validation misses | Layer 26 development misses | Layer 30 development misses |
|---|---:|---:|---:|---:|
| SS | 1.0000 | 207 | 230 | 1,257 |
| Routing, shifted | 1.0199 | 224 | 243 | 1,290 |
| Attention, shifted | 1.0071 | 219 | 229 | 1,294 |
| Both, shifted | 1.0121 | 220 | 242 | 1,293 |
| Both + rank 8, shifted | 1.0211 | 224 | 241 | 1,280 |
| Both + rank 8, first visit only | 1.0170 | 216 | 226 | 1,259 |
| Both + rank 8, rollout | 1.0139 | 211 | 246 | 1,329 |
| Both + rank 8, clean | 1.0256 | 219 | 223 | 1,277 |

Validation covers 181,056 selections across all six rows. Development
counts cover 97,792 selections at observation predictors. Ratios compare
each fit with its own uncorrected objective. All seven fits selected
epoch one of three. Replay these best trained checkpoints as diagnostics
even though the unchanged model won every validation comparison.

### Final logits after free propagation

The BF16 and SS final hidden states reproduced the previous controls
exactly. Score full-vocabulary KL(BF16 ‖ candidate) in nats on 12,224
observation and 5,633 assistant targets. The SWE subset has 4,170 and
157 targets respectively. PPL uses the actual next token. High BF16
perplexity on tool outputs and similar candidate perplexity can coexist
with substantial disagreement about the next-token distribution.

| Fit | Observation KL | Top-1 | PPL | Worst window KL | SWE observation KL | Paired 95% interval for KL change vs SS |
|---|---:|---:|---:|---:|---:|---|
| BF16 | 0 | 100% | 18,042 | 0 | 0 | |
| SS | 0.45341 | 73.91% | 18,026 | 0.72540 | 0.33769 | reference |
| Routing | 0.45596 | 74.00% | 17,957 | 0.69158 | 0.33088 | −0.02618 to +0.03324 |
| Attention | 0.45489 | 74.51% | 17,884 | 0.72318 | 0.32383 | −0.02060 to +0.03165 |
| Both | 0.44177 | 74.39% | 18,160 | 0.68615 | 0.31987 | −0.03561 to +0.01287 |
| Both + rank 8 | 0.46814 | 73.85% | 18,120 | 0.72205 | 0.32941 | −0.01502 to +0.05046 |
| First only + rank 8 | 0.45347 | 74.08% | 18,221 | 0.67974 | 0.34447 | −0.02531 to +0.02579 |
| Rollout + rank 8 | 0.46808 | 74.34% | 18,041 | 0.71354 | 0.34879 | −0.00712 to +0.03833 |
| Clean + rank 8 | 0.46160 | 73.91% | 17,924 | 0.70498 | 0.33153 | −0.01547 to +0.03461 |

| Fit | Assistant KL | Top-1 | PPL | SWE assistant KL | SWE top-1 | SWE PPL |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 0 | 100% | 2.65695 | 0 | 100% | 2.33756 |
| SS | 0.001054 | 98.83% | 2.65813 | 0.004232 | 98.73% | 2.28665 |
| Routing | 0.000997 | 98.95% | 2.65685 | 0.004051 | 99.36% | 2.29129 |
| Attention | 0.001018 | 98.65% | 2.66020 | 0.003583 | 98.73% | 2.32724 |
| Both | 0.001097 | 98.74% | 2.65775 | 0.005369 | 98.73% | 2.28310 |
| Both + rank 8 | 0.001080 | 98.86% | 2.65576 | 0.005412 | 98.09% | 2.30485 |
| First only + rank 8 | 0.001046 | 98.95% | 2.65706 | 0.004791 | 99.36% | 2.32110 |
| Rollout + rank 8 | 0.001101 | 99.09% | 2.65690 | 0.007441 | 98.73% | 2.31969 |
| Clean + rank 8 | 0.001121 | 98.81% | 2.65693 | 0.007151 | 99.36% | 2.31918 |

Bootstrap 10,000 paired draws of 13 windows, preserving token weights.
Intervals are exploratory and unadjusted for multiple comparisons. All
seven intervals against SS include zero on both roles. Combined gains
improved seven windows. As a post hoc sensitivity check, excluding the
two largest contributors to that improvement (1,544 SWE and 1,932 tool
targets) reverses the comparison from 0.45341 → 0.44177 to 0.40526 →
0.40934. Twelve of 13 windows still exceed 0.05 with combined gains.

At layer 54 attention-only tuning reduced mean relative attention error
from 11.67% to 11.47% and observation routing misses from 13,070 to
12,979. At layer 77 it reduced misses from 23,873 to 23,596. Final
observation KL still increased. Do not promote these local objectives
to pack selection criteria.

Across all 28 shared layers the gain parameters would add 0.0205 GiB
per Spark and rank 8 another 0.21875 GiB, giving modeled totals of
107.28 and 107.50 GiB respectively with the planned cache. Neither
expense is justified. These are planning estimates. Only eight experts
in one layer changed. Keep the release hold and the holdout untouched.

Run `distill_capture.py`, `distill_data.py`, `distill_train.py`, and
`distill_replay.py` after the visit experiment. Use `distill_report.py`
with the distillation directory beside the visit results. This run
resumed at the saved pre-MLP state using `distill_resume.py` after a
shape assertion mistakenly compared two copies with one. The corrected
check verified equality between both copies and exact agreement with
the earlier first-visit calibration activations before resuming.

## Full checkpoint cross-comparison

The [Xylolabs release](https://huggingface.co/Xylolabs/GLM-5.4-EXL3-3.0bpw/tree/fa2dbbb402a3be95346390d67f971b97f7e54b76)
is an external control. Download all 82 safetensors shards (288,377,388,691
bytes) and check size and SHA-256 against the pinned repository metadata.
Load all text layers, including the three dense MLPs, attention, shared
experts and the 8-bit output head. Keep the original 4-bit checkpoint
unchanged, including its native head and original calibration. Compare
both to the unquantized GLM-5.4-BF16 reference using identical PyTorch
execution, original native loop gates, BF16 reconstructed matrices,
FP32 log softmax over the full vocabulary, and FP64 sums. These are
measurements of weights in a common execution path. The publisher uses
a separate FP32 reference and an ExLlamaV3 execution path.

The reader removes 64 trailing padding outputs from the 640-wide KV A
projection. The native embeddings, final norm and both loop gates match
the source tensors exactly. For each of 2.5, 3, 3.5, 6 and 8 bits, compare
a reconstructed matrix on four random vectors with direct EXL3 kernel
multiplication. All relative output errors were below 0.002. Validate
layer tensor keys and shapes during the forward. Use each model's own
head. Projecting both streams with the same BF16 head would silently
exclude Xylolabs' head error.

### Original development comparison

Reuse the original 311,417-position BF16 and uniform 4-bit captures.
These predate embedded row lengths. Check the concatenated token IDs
and recompute the original window metrics, requiring agreement in row
order, kind, length, token count, KL sum, agreement count and both NLL
sums. The Xylolabs forward starts from its own weights and uses the same
13 intact prefixes followed by the same 56 common development windows.
The table shows token-weighted mean KL in nats. Rows overlap.

| Targets | Tokens | 4-bit KL | Xylolabs KL | 4-bit top-1 | Xylolabs top-1 | PPL BF16 / 4-bit / Xylolabs |
|---|---:|---:|---:|---:|---:|---|
| Broad assistant | 170,469 | 0.00906 | 0.02488 | 96.95% | 94.70% | 2.3632 / 2.3626 / 2.3765 |
| Broad SWE assistant | 1,369 | 0.05561 | 0.11650 | 93.79% | 92.48% | 3.2517 / 3.2590 / 3.1419 |
| Broad tool calls | 4,279 | 0.02995 | 0.06621 | 96.12% | 94.79% | 2.1057 / 2.0874 / 2.0709 |
| Broad observations | 41,882 | 1.40471 | 1.64291 | 67.60% | 63.99% | 71.639 / 71.495 / 77.357 |
| Broad all roles | 231,368 | 0.26427 | 0.32726 | 91.37% | 88.68% | 4.4521 / 4.4549 / 4.5690 |
| Intact post-tool assistant | 5,633 | 0.00405 | 0.01398 | 97.67% | 95.77% | 2.6570 / 2.6625 / 2.6535 |
| Intact SWE assistant | 157 | 0.01403 | 0.05131 | 99.36% | 95.54% | 2.3376 / 2.3299 / 2.2683 |
| Intact observations | 12,224 | 3.97565 | 4.57439 | 36.20% | 31.39% | 18,042 / 17,198 / 17,642 |
| Intact SWE observations | 4,170 | 3.80975 | 4.54917 | 35.56% | 29.28% | 17,220 / 16,246 / 14,552 |

The 4-bit pack had lower KL on all 53 broad assistant windows, all 16
windows containing tool calls and all 13 intact observation windows.
Paired 95% window bootstrap intervals for 4-bit minus Xylolabs were
−0.01926 to −0.01301, −0.05662 to −0.02526 and −0.67379 to −0.52643
respectively (10,000 draws). SWE estimates depend on only three broad
and four intact assistant windows. The two SWE panels use different
targets as well as different context. For the same 157 targets with
and without full history see the matched cropping experiment above.

The extreme result persists after excluding special IDs. On 12,202
ordinary supplied tokens BF16 put its top choice above 50% and the actual
token below 0.1% at 30.59% of positions. Its top choice matched the
actual token only 12.38% of the time. On the following 5,633 assistant
tokens these rates were 0.57% and 70.81%. KL on the first 16 tokens after
the assistant marker was 0.01224 for 4-bit and 0.04138 for Xylolabs.
On later assistant tokens it was 0.00373 and 0.01293. The supplied
assistant marker itself is excluded. This diagnostic retains the prompt
and all tool results as context. It does not test free generation.

Across all 12,224 observation targets the median KL was 2.1485 for
4-bit and 3.1669 for Xylolabs. Respectively 60.14% and 67.33% exceeded
one nat. Neither model exceeded one nat on any following assistant target.
The high-confidence BF16 misses defined above accounted for about 41%
of the observation KL on each pack. Excluding them still left 3.3580
and 3.8657 nats. This is a broad distribution shift on supplied text.
The diagnostic does not isolate whether training masks, implementation
details or other model properties account for it.

### Reverse benchmark design

The [published comparison](https://huggingface.co/Xylolabs/GLM-5.4-EXL3-3.0bpw/blob/fa2dbbb402a3be95346390d67f971b97f7e54b76/BENCHMARKS.md)
and [companion methodology](https://huggingface.co/Xylolabs/GLM-5.4-GGUF/blob/41be7be2f3c0ea55c90de057e90f6100f6235480/BENCHMARKS.md)
specify window sizes and source categories. The checked model repositories
and pinned ExLlama branch did not include the original scored tokens or
their FP32 teacher implementation. Use matched proxies for both models.

* Reply proxy uses 43 nonoverlapping 1,024-token excerpts sampled with
  seed 54 from 105 eligible excerpts in the existing development set,
  requiring 512 assistant targets in the second half. This reuses
  development dialogues. Xylolabs used 24 and 19 generated windows
  from two GGUF files. The proxy cannot reproduce their output distribution.
* WikiText uses the first 80 consecutive 512-token windows of the
  [raw WikiText-2 test split](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e/wikitext-2-raw-v1)
  joined with double newlines, without added special tokens.
* Chat uses 40 first 512-token excerpts of instruction conversations
  rendered with the native template and empty thinking blocks. Score all
  roles. The publisher's exact conversations and cropping are unknown.
* Korean/code uses 20 [Korean Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.ko)
  articles and 10 C++ and 10 Python fenced code blocks from the public
  development sources. Use 512 tokens per excerpt. The 50/50 split is
  an experimental choice. Exclude shared 48-token runs for chat and
  Korean/code against the original calibration, original evaluation
  panels and previous excerpts. Xylolabs calibration overlap is unknown.
* Each 512-token window scores 511 next-token targets. Both candidate
  models use their own output heads. Keep the two BF16 reference batches
  separate for gate, norm and MLP operations while sharing weight loads.
  Require identical ordered token IDs and sequence lengths.

To reproduce, place the pinned Xylolabs checkpoint under `audit/xyl`
in the scratch workspace alongside the original comparison inputs. Supply
the test parquet and first Korean Wikipedia shard as `audit/wiki.parquet`
and `audit/ko.parquet`. Use DuckDB to read both. Run `xy_reader.py`,
`xy_reverse.py` and `xy_text.py`. Use `xy_replay.py MODEL TASK` for
both `ours` and `xy` with `dev` and `reverse`. If a candidate finished
before both references, use `--rescore` after they finish. Run
`xy_positions.py` and `xy_attribution.py TASK` for the position and
surprise diagnostics. Run `xy_report.py audit/xytest dev reverse`
for summaries and paired comparisons.

### Matched reverse results

| Panel | Targets | 4-bit KL | Xylolabs KL | Xylolabs published KL on its own samples | 4-bit top-1 | Xylolabs top-1 | PPL BF16 / 4-bit / Xylolabs | Lower KL for 4-bit |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| Reply proxy | 22,016 | 0.00952 | 0.02494 | 0.0460 / 0.0405 | 96.75% | 94.51% | 2.3426 / 2.3430 / 2.3608 | 43/43 |
| WikiText-2 | 40,880 | 0.04761 | 0.15077 | 0.1323 | 92.97% | 87.32% | 3.6056 / 3.6590 / 3.9109 | 80/80 |
| Korean/code | 20,440 | 0.02199 | 0.04675 | 0.0786 | 96.34% | 94.56% | 2.2007 / 2.2067 / 2.2401 | 38/40 |
| Empty-thinking chat | 20,440 | 0.30167 | 0.40556 | 0.3034 | 84.91% | 80.88% | 14.9465 / 15.0610 / 14.9961 | 39/40 |

The 4-bit checkpoint gave lower KL in 200 of 203 windows. Window-level
95% paired bootstrap intervals for the difference were −0.01839 to
−0.01281, −0.11361 to −0.09332, −0.03362 to −0.01706 and −0.12413 to
−0.08435 in table order. These are descriptive. Windows from a common
dialogue or adjacent Wikipedia text may be dependent. Chat PPL slightly
favored Xylolabs despite the KL ordering. The results compare checkpoints
at different sizes, not quantizer efficiency at equal size.

The original mistake was treating likelihood of an external tool payload
as a proxy for the model's ability to generate a call and use the result.
The 0.97923 non-assistant result came from a different, older panel.
It included 49,693 observation targets out of 68,724. Its severity was
real, but its relevance to task success was untested. The observation
criterion of 0.05 remains unmet by both checkpoints. Keep the release
hold. Do not infer functional tool-use accuracy from teacher-forced KL.
Before paying for a new fit, compare generated calls, argument validity,
and answers after controlled changes to the supplied tool result against
BF16. Keep the observation metric and the assistant metrics separate.

### Chat KL by role and answer position

Reproject the saved 40 empty-thinking windows using each pack's output
head. Each window contains a start pair, two system markers, a user
marker, an assistant marker, and an adjacent pair of thinking tags.
Exclude the initial token, which has no preceding predictor. The system
category includes the template's reasoning-effort text. Formatting
includes the other start token and role markers. The two tags contain
no reasoning text. The five categories partition all 20,440 targets.
Verify the original token counts, KL sums, agreement counts and both
negative log likelihood sums separately for all windows and both packs.

| Target | Count | 4-bit KL | Xylolabs KL | 4-bit share of total KL |
|---|---:|---:|---:|---:|
| System | 920 | 0.23480 | 0.21159 | 3.50% |
| User | 2,536 | 0.19236 | 0.30486 | 7.91% |
| Formatting | 200 | 0.08562 | 0.23508 | 0.28% |
| Thinking tags | 80 | 0.06488 | 0.14130 | 0.08% |
| Assistant answer | 16,704 | 0.32567 | 0.43484 | 88.22% |
| All | 20,440 | 0.30167 | 0.40556 | 100% |

All 40 original 4-bit answer means exceeded 0.05 nats. The median
across windows was 0.29665. For each window, answer positions 129
onward had higher mean KL than the first 64. These are teacher-forced
predictions on the same text. Generation errors cannot accumulate
through different sampled prefixes in this measurement.

For the matched condition, locate each row by exact token sequence in
the original instruction data and restore the original reasoning content
using the native template. Require identical tokens through the opening
tag and from the closing tag through the end of the original excerpt.
Run BF16 and both complete packs on the longer inputs and compare each
pack to BF16 under the same condition. This changes the context length
and the positions of the answer tokens as well as the reasoning content.
It does not test a native switch for disabling reasoning or free generation.
Use `xy_thought.py prepare`, followed by `xy_thought.py ARM` for
`teacher`, `ours` and `xy`, then `xy_chat.py empty`,
`xy_chat.py restored` and `xy_chat_report.py audit/xytest`.

| Answer positions | Targets | 4-bit empty | 4-bit restored | Xylolabs empty | Xylolabs restored |
|---|---:|---:|---:|---:|---:|
| 1–16 | 640 | 0.04291 | 0.00469 | 0.07993 | 0.01488 |
| 1–32 | 1,280 | 0.04882 | 0.00452 | 0.08384 | 0.01469 |
| 1–64 | 2,560 | 0.06774 | 0.00506 | 0.11395 | 0.01685 |
| 65–128 | 2,560 | 0.18812 | 0.00451 | 0.26504 | 0.01682 |
| 129 onward | 11,584 | 0.41306 | 0.00407 | 0.54328 | 0.01495 |
| All answers | 16,704 | 0.32567 | 0.00429 | 0.43484 | 0.01552 |

For both packs, mean answer KL fell in every conversation. Paired
95% intervals for restored minus empty were −0.37216 to −0.27315
and −0.47646 to −0.36425 respectively (10,000 conversation draws).
Answer top-1 agreement rose from 85.56% to 97.64% for 4-bit and from
81.68% to 95.31% for Xylolabs. Answer PPL changed from 8.9141 / 8.9759 /
8.9604 to 2.2386 / 2.2357 / 2.2562 (BF16 / 4-bit / Xylolabs).
On the 103,924 restored reasoning tokens KL was 0.00495 and 0.01459
respectively. These tokens are excluded from answer comparisons.

Even the unchanged system prefix showed a 4-bit KL change from 0.23480
to 0.15511. User KL changed from 0.19236 to 0.19628. The earlier
batch-layout finding applies here. A longer batch can change arithmetic
before any reasoning appears. The paired result measures the combined
effect of restored source context, positions and execution layout.
Replaying an existing answer after removing its reasoning is a stress
test. Scores do not establish live answer quality in either condition.

## Autoregressive test with an empty thinking block

[Z.ai's GLM-5.4 settings](https://docs.z.ai/guides/llm/glm-5.4) support
enabled thinking only. Force a closing thinking tag immediately after
the opening tag in the generation prompt. Test the original 4-bit
checkpoint on every fifth prompt from the 40-window instruction panel
(starting at zero). Retain each original prefix through the closing tag.
Generate up to 256 tokens per prompt by greedy decoding and again by
sampling at temperature 1, top-p 0.95 and seed 54. Include 12 additional
greedy checks. Stop each response on the checkpoint EOS IDs and exclude
the stop token from KL. No answer tokens were supplied to the generator.

The cached path uses 106 KV banks, native BF16 loop arithmetic, and
direct EXL3 expert multiplication with FP16 inputs and BF16 output
conversion. The first-cycle KV and the second-cycle sliding window
participate in one softmax. All positions fit inside the 2,048-token
index limit, so use the full causal index set. The single B300 held
all native text modules and 48 layers of expert codes. The other 27
layers' codes were in host RAM and transferred on demand. This is an
offline fidelity check. No production throughput claims follow.

Reproject the saved live states at the original batch dimensions and
verify every greedy choice including EOS. Separately replay the generated
sequences through BF16, the 4-bit and Xylolabs checkpoints with the common
weight reconstruction path. Include length-matched source answers, using
the same prompt and the same number of scored answer tokens. Thus all
columns use KL(BF16 ‖ candidate) evaluated on the indicated prefix.
Only the 4-bit pack generated fresh answers.

| Answer source | Tokens | Live 4-bit KL | Replay 4-bit KL | Xylolabs KL | Live top-1 | Replay top-1 | Xylolabs top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fresh greedy | 2,019 | 0.02650 | 0.03115 | 0.07742 | 94.85% | 94.40% | 90.49% |
| Source matched to greedy | 2,019 | — | 0.22958 | 0.34628 | — | 87.07% | 83.51% |
| Fresh sampled | 2,039 | 0.02680 | 0.02646 | 0.07002 | 94.41% | 94.80% | 90.34% |
| Source matched to sampling | 2,039 | — | 0.23109 | 0.34392 | — | 87.25% | 83.47% |

The 4-bit replay KL decreased on all eight prompts with each decoding
method. A paired prompt bootstrap with 10,000 draws and seed 54 gives
95% intervals of −0.271 to −0.134 and −0.282 to −0.136 respectively.
The greedy and sampled sets reuse prompts. The candidate selected the
tokens and may favor its own distribution. The fresh live mean was
0.02665, 94.63% agreement. One greedy reply averaged 0.05533. Cached
and replayed 4-bit top choices agreed on 95.49% of greedy and 95.24%
of sampled targets, so treat small differences cautiously.

| Position | Greedy live KL | Sampled live KL | Greedy-length source 4-bit replay KL | Sampled-length source 4-bit replay KL |
|---|---:|---:|---:|---:|
| 1–64 | 0.02607 | 0.02562 | 0.07297 | 0.07306 |
| 65–128 | 0.02791 | 0.03091 | 0.21110 | 0.20942 |
| 129 onward | 0.02600 | 0.02532 | 0.31967 | 0.32174 |

Fourteen natural replies reached the cap. No continuation reopened
thinking. Eight of 12 checkable outputs contained the correct answer.
Six passed the grader that accepts fenced JSON. The arithmetic and clock
answers added explanation. Two inventory answers repeated the initial
stock, the Python trace gave 91 instead of 95, and doubling repeated
each number twice until cutoff. On all four errors the BF16 replay
preferred every emitted token including EOS when present. This is
prefix-conditioned evidence of shared mistakes. BF16 did not generate
independently. High prediction agreement does not certify task success.
The evidence supports retiring the stripped-source score as an estimate
of live KL. Keep the stress test and the separate observation hold.

Use a fresh scratch directory `audit/live` and the existing comparison
assets. Run `live_weights.py` with `live_decode.py` and `live_tasks.py`
on the import path. After generation run `live_replay.py ARM` once each
for `teacher`, `ours` and `xy`, followed by `live_score.py`. The local
reproducer invokes generation immediately after loading weights. The
original run waited for the driver to be installed while weights loaded.

## What 30 tokens/s would require on four Sparks

These are single-request engineering thresholds, not serving measurements.
Run `decode_target.py --audit audit` on the original BF16 visit traces to
count the union of expert IDs in adjacent assistant predictors. With
5,633 targets, windows of 1, 4, 6 and 8 positions averaged 8.00, 22.99,
31.07 and 38.26 unique experts per routed visit. At six positions there
were 5,568 windows. Placing whole experts by ID modulo four made the
busiest rank average 10.49 experts per visit versus 7.77 with ideal
four-way tensor sharding. These are true continuations. Incorrect
drafts can change overlap.

Run `decode_target.py` without arguments for the latency model. Assume
short context, one read of each active weight per pass per visit,
four-way tensor parallelism inside every expert, shared weight reads
across verification rows and 215 decimal GB/s per rank. The
[Ergo kernel profile](ergo-decode-profile.md) measured 215–223 GB/s
on expert kernels and 234 GB/s streaming. The [GLM-5.3 profile](../model_cards/GLM-5.3-NF4I8-GPTQ-H32-g128.md)
measured 7.9 ms for 162 collectives. The illustrative 10 ms for all
additional target overhead and 3 ms per serial draft are optimistic
assumptions. Include the draft's head and communication in that budget.

Keep 4-bit routed experts. Narrow Q A/B, KV A, O, dense and shared
FFNs and output head. Model one FP16 scale per 64 weights. Keep KV B,
routers, indexers and norms native. Skip the second index search on
repeated visits. Include the router and index weights and omit small
norms, biases, embedding lookup and control metadata in traffic estimates.
Assume a constant conditional acceptance probability p for illustration.
With n−1 drafts expected committed tokens are 1 + p + … + p^(n−1).
Use actual committed tokens per verification pass in real testing.

| Projection bits | Draft tokens | GB/rank per pass | Modeled ms/pass | Committed tokens needed for 30/s | Conditional acceptance needed |
|---|---:|---:|---:|---:|---:|
| 16 | 3 | 25.98 | 139.8 | 4.20 | impossible with 4 outputs |
| 16 | 5 | 29.92 | 164.2 | 4.92 | 92.0% |
| 8 | 3 | 19.54 | 109.9 | 3.30 | 87.2% |
| 8 | 4 | 21.57 | 122.3 | 3.67 | 84.5% |
| 8 | 5 | 23.48 | 134.2 | 4.03 | 83.7% |
| 6 | 5 | 21.82 | 126.5 | 3.79 | 81.2% |

With 8-bit projections and five drafts, 200 GB/s, 15 ms target overhead
and 4 ms per draft instead require 4.57 committed tokens in 152.4 ms
(89.0% conditional acceptance). At 190 GB/s, 20 ms and 5 ms the
requirement rises to 5.06 in 168.6 ms (93.1%). Reaching 30/s under
90% conditional acceptance requires at most 156.19 ms per pass.
Changing to whole-expert placement would add about 5.3 GB to the
average busiest-rank traffic per six-row pass before overlap.

The 8-bit overlay saves 4.50 GiB per rank on physical weights, leaving
about 2.74 GiB under the planning cap with the 1M cache allocated for
the draft weights, additional cache and other unbudgeted allocations.
Check the actual memory plan before assuming it fits. The original
pack excludes the draft. Do not treat any of the latency scenarios
as full-context results. A 1M-token index scan alone reads 1.41 GB
per rank under ideal four-way sequence sharding, per independent scan
of the 21 index banks. Reuse keys across verifier rows where possible.

### Halving weight reads per plain decode step

The corrected table above uses the checkpoint query expansion shape
16,384 × 2,048. The previous calculation doubled the output dimension,
overcounting 1.778 GB per rank per step. Summing the checkpoint headers
over all visits, including norms and biases, gives 18.686 GB. The
simplified calculator gives 18.682 GB. Both assume a single read of
each required matrix per visit and perfect tensor sharding of the
routed experts. They exclude KV traffic, drafting, and temporary buffers.

For a tighter target of 9.34 GB, retain every routed expert and use
one FP16 scale per group of 128 on narrowed matrices. The following
options all use 6-bit dense MLPs and an 8-bit head. The first numeric
column covers Q A, KV A, Q B and shared experts. Index refers to
indexer projections only. Keep router weights native.

| Option | Common bits | O bits | KV B bits | Index bits | Single GB/rank | Four-row GB/rank | GiB saved/rank |
|---|---:|---:|---:|---:|---:|---:|---:|
| Split Q A and KV A across four ranks | 6 | 5 | 16 | 16 | 9.22 | 16.52 | 6.58 |
| Replicated Q A and KV A | 5 | 5 | 8 | 8 | 9.18 | 16.48 | 6.66 |
| Replicated, keep KV B native | 5 | 4 | 16 | 8 | 9.23 | 16.53 | 6.62 |

Require kernels reading the packed widths directly. Padding, re-reading
tiles or expanding weights in memory may invalidate these projections.
Splitting the latent projections requires gathering 2,624 BF16 values
per row before normalization, potentially 106 extra synchronization
rounds. The 0.98 GB saving over identical widths with replication buys
about 4.6 ms at 215 GB/s, or 43 microseconds per visit. Benchmark
exposed latency before selecting it. Lower precision for the indexer
can alter attention selection. Neither fidelity nor throughput is
established for these variants.

### Projection replay and a 10 GiB read budget

Keep the original 4-bit EXL3 routed experts, BF16 router, native loop
arithmetic and norms. Simulate signed symmetric group quantization over
128 input channels with max-based initialization, one least-squares
scale update rounded to FP16 and a final rounding pass. Rotated variants
apply a deterministic signed Hadamard transform per group before coding,
then invert before BF16 replay. Leave the 8-bit vocabulary head unrotated.
This estimates the numerical effect of the weights. A kernel that rotates
activations instead will need its own parity test. No expert refit, new
calibration or final holdout evaluation is involved.

Run in the prepared audit environment with the GLM scripts on PYTHONPATH.

```sh
python projection_replay.py screen base split6 local5 local4out six rotated index8 shared5 lean eight
python projection_replay.py confirm base rotated lean rotated7
python projection_report.py audit/projection/screen
python projection_report.py audit/projection/confirm
python projection_plans.py
```

All 106 visits use each candidate's own hidden states, attention selection
and routes. Require bitwise recovery of the original pack's saved final
states. The second command also runs the seven-bit mix on the short panel.
Report token-weighted forward KL from the unquantized BF16 teacher in nats,
top-1 agreement and target perplexity. Pair by window, checking counts
and teacher loss sums before resampling windows 10,000 times. Intervals
describe variation in these development samples, with no correction for
selecting candidates on the same data. Fresh continuations were sampled
from the original pack and then teacher-forced for every arm.

The following estimates assume four ranks, tensor sharding within each
routed expert, sharded Q A and KV A, and sharded index query projection
output rows gathered before scoring. Keep the router replicated. Include
the 21 index bank scans at 256 bytes per position divided across four
ranks, and charge each rank all selected latent rows at 656 bytes each
(106 × 2,048 plus 28 × 128). The last two columns allow for the entire
1,048,576-position cache. All sizes are GiB per Spark. The control uses
the original replicated A projections and indexer.

| Layout | Q A/B, KV A, shared | O | Dense | KV B | Index projections | Weight reads | Reads including cache | Resident weights and cache |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Control | 16 | 16 | 16 | 16 | 16 | 17.402 | 18.850 | 109.51 |
| Rotated seven | 7 | 6 | 6 | 8 | 8 | 8.509 | 9.956 | 102.78 |
| Rotated six | 6 | 6 | 6 | 8 | 16 | 8.301 | 9.749 | 102.65 |
| Lean | 5 | 5 | 6 | 8 | 8 | 7.665 | 9.113 | 102.16 |

Count each packed weight and scale once per visit. Actual DRAM traffic
also depends on alignment, tile reloads, activation and scratch reads,
collectives and how attention is implemented. Keep weights packed through
the matvec and avoid materializing the index scores in DRAM. Validate
with hardware counters before claiming the limit. Sharding the BF16
router saves another 0.226 GiB per token but adds 103 gathers. Each
must expose less than 11 microseconds to save time at 215 GB/s. The
native index projection split saves 0.246 GiB over 21 gathers, worth
59 microseconds each. These exchanges are in addition to the 106 A
projection gathers.

For the rotated six-bit case, the 30/s target requires 314 GB/s just
for these single-token reads. With five drafts, sharing one scan of
each index bank across six verifier rows, the model estimates 20.89
GiB per verification pass. Assume 31.073 distinct experts per visit
from true continuations, 215 GB/s, 10 ms other target overhead, 127
extra gathers at 7.9 ms per 162 operations and 3 ms per draft. It takes
4.07 committed tokens per 135.5 ms pass (84.1% constant conditional
acceptance) to reach 30/s. Repeating the index scan for every row raises
that to 5.05 per 168.3 ms (93.0%). Draft traffic is outside the target
read estimate. These are feasibility calculations. Neither acceptance
nor serving speed has been measured for these layouts.

### Lossless BF12 on the remaining native matrices

Run `python tools/glm54/projection_bf12.py > inventory.json` from the
model directory with the script in its checkout, then
`python tools/glm54/projection_plans.py --bf12 inventory.json` using
the same script root. The first command compiles the host codec sections
of dgpp's BF12 GEMV sources using g++ and checks every decoded bit.
All 75 routers and 63 index matrices, including the alternative four
slices of each index query matrix, round-tripped. No row fell back to
raw storage. The 17,452 router escapes and 31,031 index escapes refer
to physical matrices before repeating the loop. Charge the entire
allocated payload for each visit, including pad rows and escape tables.
Take the largest shard, with the router replicated throughout.

| Active matrices | Native bytes | BF12 bytes |
|---|---:|---:|
| Routers | 324,009,984 | 244,578,720 |
| Index, replicated | 393,609,216 | 296,648,660 |
| Index, sharded query | 129,368,064 | 97,873,376 |

Apply BF12 to routers in all three layouts. Only rotated six has
native index matrices left to compress. Leave normalization, biases,
loop arithmetic and the embedding lookup unchanged. No native backup
copy is included in the resident estimate.

| Layout | Weight GiB | With full-context reads GiB | Margin MiB | Resident GiB |
|---|---:|---:|---:|---:|
| Rotated seven | 8.435 | 9.882 | 121 | 102.73 |
| Rotated six | 8.198 | 9.645 | 363 | 102.56 |
| Lean | 7.591 | 9.039 | 985 | 102.11 |

With BF12 the replicated index option for rotated six comes to
9.831 GiB, eliminating 21 gathers. Sharding it buys 44 microseconds
per gather at 215 GB/s. For the sharded variant with five drafts
and a shared index scan the updated model requires 4.05 committed
tokens per 135.0 ms pass. Verify the GEMV reduction order, routing
and attention selection on hardware. Host round-trip correctness
alone does not establish end-to-end parity.

### Replay results for the three finalists

Both controls matched the original saved hidden states bit for bit.
The short screen also gave identical per-window scores for local5 and
lean, and for six and index8. Short sequences cannot validate sparse
index selection. The confirmation run used 311,417 development positions
and 124,404 restored-reasoning positions per arm. Rows below overlap.

| Panel | Tokens | Control KL | Seven KL | Six KL | Lean KL | Seven top-1 | PPL BF16 / seven |
|---|---:|---:|---:|---:|---:|---:|---:|
| Generated no-think continuations | 4,058 | .028795 | .033353 | .033830 | .043216 | 93.815% | 1.39928 / 1.39970 |
| WikiText | 40,880 | .047609 | .050148 | .052590 | .067276 | 92.759% | 3.60558 / 3.65806 |
| Reply excerpts | 22,016 | .009517 | .010522 | .011331 | .016660 | 96.466% | 2.34260 / 2.34208 |
| Broad assistant | 170,469 | .009058 | .010486 | .011058 | .016581 | 96.751% | 2.36319 / 2.36341 |
| SWE assistant | 1,369 | .055609 | .053217 | .062744 | .065920 | 94.083% | 3.25173 / 3.22144 |
| Tool calls | 4,279 | .029951 | .032015 | .037456 | .043151 | 96.167% | 2.10572 / 2.09159 |
| Broad observations | 41,882 | 1.404714 | 1.423263 | 1.440224 | 1.552326 | 67.377% | 71.639 / 72.694 |
| Intact observations | 12,224 | 3.975647 | 4.033973 | 4.047842 | 4.364725 | 35.635% | 18042 / 17648 |
| Intact post-tool assistant | 5,633 | .004049 | .004739 | .005256 | .008825 | 97.160% | 2.65695 / 2.65547 |
| Restored reasoning | 103,924 | .004950 | .005429 | .006244 | .009826 | 96.962% | 3.57521 / 3.57448 |
| Answer after reasoning | 16,704 | .004288 | .005052 | .005502 | .009605 | 97.258% | 2.23859 / 2.24222 |

Seven costs 242 MiB more reads per Spark than six. The paired 95%
interval for seven minus six KL is −0.001060 to −0.000076 on broad
assistant and −0.001070 to −0.000635 on reasoning. Tool calls span
−0.01210 to +0.00230 and SWE spans −0.02079 to +0.00116 on only
three windows. Avoid claiming a SWE improvement. Observation and forced non-thinking scores are diagnostics only.
The development comparison favors seven on reasoning and assistant KL.
Prioritize seven for a packed-kernel test with six as the fallback
if the small traffic margin or long-context index selection fails.

### Thinking coverage audit superseding the unfiltered finalist rankings

A role label alone cannot establish that a turn has reasoning. The GLM
template can emit an empty thinking block when source reasoning is absent.
Run `python thinking_coverage.py > audit/projection/coverage.json` in
the prepared model directory. Use `projection_report.py audit/projection/confirm`
for selection and `--diagnostics` for the historical unfiltered tables.
Keep the coverage file with its exact input panel. The report checks
window indices and counts. Only whole windows in which all targets for
that role have visible nonempty thinking are eligible because the archived
sums cannot separate individual tokens. This does not verify intact
history, complete schemas or independently generated reasoning.

All 1,369 broad and 157 intact SWE targets follow empty blocks. No
thinking-enabled SWE estimate survives. Of 4,279 call targets, 1,020
follow empty blocks. Seven fully classifiable thinking windows contribute
478 targets. Cropped or mixed windows account for the remainder.

| Eligible targets | Count | Control KL | Seven KL | Six KL | Seven top-1 | BF16 / seven PPL |
|---|---:|---:|---:|---:|---:|---:|
| Calls | 478 | .041184 | .050736 | .045632 | 96.653% | 2.10765 / 2.06444 |
| Assistant | 29,416 | .007729 | .009316 | .009765 | 97.138% | 2.49319 / 2.48896 |
| Intact post-tool | 5,476 | .003762 | .004399 | .004767 | 97.115% | 2.66672 / 2.66682 |

Window 66 has a 31-token get-library-docs call. It contributes 49.5%
of seven's eligible call KL. Its prefix lacks a visible user marker.
Keep it in the result. The paired 95% interval for seven minus control
is −0.03091 to +0.08197. Collect intact examples before ranking call quality.

The corrected native Ergo conversion, excluding seeded random rows, has
1,376 call openers. Of those, 479 follow visible nonempty reasoning,
589 follow empty blocks, and 308 lack visible reasoning evidence.
This counts openings, not distinct tasks. The original routed experts
used the legacy conversion. Compare identical selected experts under
legacy, corrected and corrected plus reweighted native data, holding
bits, token budget, loop math and evaluation fixed. Separately compare
projection fitting methods because the current overlay uses weight
rounding without activation calibration. Keep evaluation traces separate.

### Mixed-seven calibration and first build

This run keeps the development-screen projection recipe and native loop
arithmetic fixed. Refit all routed experts at four bits using the corrected
GLM conversion plus complete NVIDIA reasoning turns. The activated expert
covariances and error-compensated down projections use the new mix. No
additional activation-based projection optimization or per-expert bit
change is in this candidate. Retain source BF16 router values for lossless
BF12 packing at runtime.

| Input | Pinned NVIDIA revision or source | Selected rows | GLM tokens |
|---|---|---:|---:|
| Ergo | corrected native v2 | 1,251 | 3,891,273 |
| Nemotron-SFT-Agentic-v2, data/tool_calling.jsonl | 7c804833427f633ccd53b582dbf02525fd680f78 | 255 | 833,881 |
| Nemotron-RL-Agentic-SWE-Pivot-v1, train.jsonl | c08303acb41ec81431cac9a6672782025324917f | 91 | 554,419 |
| Nemotron-Terminal-Corpus, dataset_adapters/swe.parquet | 67a3e039a1b07079c04dcf9d0d03fc5798e24fd9 | 40 | 276,045 |

Also downloaded Nemotron-RL-Agentic-Function-Calling-Pivot-v1 at
6a001bae8b0558031c346e815fbb54ed18b3b772 as a reserve. Check for
duplicates before using any reserve as an evaluation set. No NVIDIA
sample should be executed. Use the recorded tool outputs as context.

The earlier 1,376 count included 308 non-assistant markers. The corrected
Ergo-only conversion has 479/1,068 assistant calls with visible reasoning
(44.9%). The new mix has 1,326/1,768 (75.0%). This is a coverage measure.
It cannot predict KL. The historical in-band calibration "calls" counter
includes schema examples. Use assistant_calls for comparisons.

For a bounded pilot, nemotron_pool.py scans from the beginning of the
selected files until its source token limits. It deduplicates by initial
user request, SWE instance or terminal task within each source. This
sampling can favor earlier sources. Normalize structured arguments, keep
the supplied reasoning summaries on SWE turns, and stop terminal histories
on assistant turn boundaries. Use the pinned tokenizer and template.
Run build_mix.py in the model directory after staging the three pools
under mix7. The 48-token exclusion covers the entire original common
development and holdout windows. Check additional intact diagnostics
from the first user message, since the static tool instruction is shared.
Four proposed SWE rows were excluded. The original Ergo inputs retain
their existing panel exclusions. Verify future evaluation masks against
the exact combined calibration before scoring.

Run mix_reference.py for 242 rows (816,221 tokens) with the same source
proportions for second-visit BF16 inputs. Run mix_pack.py project to
encode non-expert weights, then mix_pack.py pilot for one full MoE layer
on four rows. mix_queue.sh takes the projection and reference PIDs, runs
the pilot after projection validation and waits for a matching reference
before invoking mix_pack.py fit. Keep scratch and outputs on persistent
storage. Do not reuse the legacy pack reader for this format.

Each projection stores a tensor of unsigned bytes shaped [rows, groups,
bits, 16] with low bit planes first. Each byte covers eight adjacent
columns, low bit first. Subtract the signed positive bound and multiply
by the group FP16 scale, then invert the seeded rotation except for the
vocabulary head. The MixedSeven reader joins the projection and EXL3
shards per layer. The pack has no serving or quality certification until
the actual saved pack passes matched downstream evaluation.

### Mixed-seven v2 matched evaluation

The completed checkpoint contains 154 weight files totaling 381,397,215,660
bytes. The original 4-bit checkpoint used 401,625,170,772 bytes. This
comparison changes calibration, expert fits and projection precision
together. Both packs used native loop arithmetic.

For reproduction, use the archived build manifest at Hub revision
`e0da6a753fde46c91f0b694a74f654be33a9cfab` of
`HawkBearPig/GLM-5.4-EXL3-4.00bpw-v2` for the mix_eval.py digest check.
The subsequent release manifest adds the card, reader and reports.
The original baseline, source BF16, frozen data pools, original calibration
and converted v2 calibration are also required. With the GLM scripts on
the Python path, stage the long terminal pool from mix_long.py alongside
the other three evaluation pools. From the model workspace, use a fresh
evaluation directory and run the following sequence once.

```sh
set -e
mkdir -p mix7/eval/{bf16,original,v2}
python -m mix_holdout
for arm in bf16 v2 original; do
    python -m mix_forward "$arm"
done
python -m mix_score hold
```

Preserve the frozen panel and its order across all three arms. Each
forward pass processes 1,128,720 tokens across 225 input sequences.
Of these, 156 contain eligible predictions. Only assistant targets with
visible reasoning count. Keep tool results in the prefix and mask targets
covered by any exact 48-token calibration match. Use the full vocabulary
and compare each arm with unquantized BF16 on identical histories.
The first three rows partition the pooled result. The remaining rows
are subsets of the additional sessions.

| Panel | Targets | Original KL | V2 KL | Original top-1 | V2 top-1 |
|---|---:|---:|---:|---:|---:|
| Common | 92,670 | .008208 | .009093 | 97.02% | 96.85% |
| Additional sessions | 149,972 | .006450 | .006651 | 97.55% | 97.50% |
| Long terminal | 98,758 | .004736 | .004821 | 97.89% | 97.80% |
| SWE decisions and history | 22,661 | .009245 | .009569 | 97.66% | 97.68% |
| Calls | 13,142 | .006655 | .006439 | 98.43% | 98.52% |
| Post-tool assistant | 66,467 | .004719 | .005153 | 97.86% | 97.85% |

Across all 341,400 targets, original and v2 KL were .006431 and .006784.
Perplexity was 2.13932 for BF16, 2.13744 for original and 2.13861 for v2.
Both packs matched every BF16 top choice on 208 of 290 complete additional
calls and 21 of 47 common calls. Paired 95% row bootstrap intervals for
relative KL change excluded zero on the common panel (+4.85% to +16.65%)
and post-tool replies (+4.48% to +13.87%). The additional call interval
spanned −15.48% to +10.72%. These results establish a fidelity cost on
some panels and leave a tool-call improvement uncertain. The longest
input contained 16,155 tokens. Serving traffic and speed remain estimates.
