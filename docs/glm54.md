# GLM-5.4 EXL3 text inference

The four-rank template in `deploy/cluster_glm-5.4_exl3-4.00bpw-v2_w4.example.json`
targets [HawkBearPig's mixed-seven pack](https://huggingface.co/HawkBearPig/GLM-5.4-EXL3-4.00bpw-v2).
Use the full snapshot with its original shard names, tokenizer, chat template,
configuration and recipe. The expert keys repeat across files. The layer
number in each filename is part of the key.

This path serves text with thinking enabled by the pack's chat template.
The vision tower, projection editing and runtime adapters
are outside its scope. The example provisions 81,920 total cache slots
across eight concurrent requests. Each rank retains the latent history for
every visit. A million slots would require a different cache layout.

## Xylolabs 3.0 bpw

Use `deploy/cluster_glm-5.4_exl3-3.0bpw_w4.example.json` with the
[December 26 snapshot](https://huggingface.co/Xylolabs/GLM-5.4-EXL3-3.0bpw/tree/075e74aaeb4d2eab1d406bf16f6f3e1b4dccbabc).
Its 82 weight shards use fully qualified tensor names. The resident image
key includes the snapshot path so that different Hub revisions with
identical tensor headers stay separate. If you replace files in place,
use a new snapshot directory.
Keep BF16 weights at `checkpoint` and use `glm54-split` for TP4 graph
decode or `checkpoint` for replicated QKV-A. The mixed-seven O projection
options apply only to the HawkBearPig layout.

| Physical layers | Gate and up | Down |
|---|---:|---:|
| 3–13 | 1.5 | 1.5 |
| 14–25 | 2.5 | 2.5 |
| 26–53, both visits | 3.5 | 3 |
| 54–77 | 3.5 | 3.5 |

Fractional trellises alternate shorter and longer state steps, starting
with the shorter one. The loader permutes whole 16×16 tiles and preserves
both FP16 scale vectors. Gate and up use independent input rotations.
Attention, the index query and both dense and shared MLPs use the native
six-bit kernels. The engine casts the plain FP16 router, KV-B and remaining
FP16 indexer weights to the BF16 activation format on load.

For an unpooled Xylolabs prefill chunk ending at or before token 2,048,
every visible key fits in the selection. The indexer writes positions
zero through the current position, followed by padding. It skips the
index query, score weights and ranking. It still rotates and stores the
keys for subsequent chunks. A chunk crossing the cutoff runs the usual
scorer for the whole chunk. Both paths retain the ordered lists used by
the second visit.

When an in-memory prefix hit replays the final prompt token, the
Xylolabs path uses the original attention tile size to select the query
absorption and value expansion kernels. A one-row replay of a tensor
core tile still uses tensor cores. The recorded size applies only at
that boundary. A new suffix records its own shape.

In the TP4 split QKV-A decode graphs, one kernel projects the 128
index key channels and the 32 score weights. Each row uses the same
FP32 accumulation order as a single-row BF16 GEMV. This matters once
keys compete for the last place in the selection. A change in the
summation order can replace a key even with identical hidden states.

For split Xylolabs decode graphs through eight rows, the index query
projection and its light L2 prefetch check the positions on the GPU.
If every live row sees at most 2,048 tokens, the selector uses all of
them in order. The projection clears its unused output, while the
ordinary index key projection and append still run for future sparse
queries. A proposal at zero-based position 2,048 or later keeps both
projections for the whole batch. Graph replay can move in either
direction across this boundary without recapture. All split blocks
make the same decision before touching the completion counters.

In TP4 the routed down projection reads four 128-column windows. Through
16 verification rows a given expert has at most 16 assignments, so its
run fits in one tile. These grids use two stages of shared memory, including
the 3-bit down projections in the repeated layers. Wider grids keep the
long-run kernel. During prefill the GPU splits populated expert segments
into pieces of at most 64 rows, preserving the gather offsets and the
order of the FP32 weighted sum. This removes a host synchronization on
each routed visit. The TP4 grouped projections use two stages per tile.

During unmasked TP4 prefill, the Xylolabs path walks the eight routes
of each token. The segmenter's inverse map gives the destination of
each rotated row. The gate and up rotations use distinct FP16 scales.
One block computes both projections for up to 32 rows of one expert.
The two FP32 dot products keep their original accumulation order. Each
warp rounds the gate, up, SiLU and product to BF16 before rotating the
product directly into the down projection's FP16 input. This avoids
writing and reading three BF16 buffers. The FP32 down projection and
weighted sum are unchanged. Masked batches and chain dumps keep the
separate launches.

In captured Xylolabs decode with at most eight rows, the shared MLP
runs first when weight prefetching is enabled and there are no predicted
expert hints. Its weights were requested during the attention reduction.
Running it before the routed experts shortens the time those weights
must stay in L2. The two paths read the same normalized input and write
separate outputs. The final fold still accumulates the eight routed
contributions in the original order and adds the shared output last.

For one to eight rows of width 6,144, the fused residual add and RMSNorm
keep twelve rounded values per thread in registers. The first warp
reduces the 512 partial sums in the original order, first across warps
and then across lanes. The FP64 sum and both BF16 rounding steps of
the norm are unchanged. The CUDA test `glm_loop_short_residual_norm`
checks the residual and the normalized output separately against the
two unfused launches, including the nine-row fallback.

QKV-A uses complete 128-output rotation blocks. The Q slices have 768,
768 and 512 outputs. Rank 3 projects 640 KV outputs, of which 576 are
live after rotation. The normalization and RoPE kernels read the gathered
rank-major rows directly. Prefill uses the same slice shapes and split-K
boundaries. The target head runs its eight-bit trellis with FP32 output.
Ranks whose vocabulary boundary cuts a rotation block compute the full
block and retain their own logits. When draft screening is enabled, the
drafter also gets a BF16 lookup table reconstructed from those head weights
for candidate rescoring. The screen never filters the target logits.

Run the following checks after building the corresponding targets. Set
`SNAPSHOT` to the local snapshot directory and `BUILD` to the build directory.

```sh
"$BUILD/glm_dsa_bind_check" --config "$SNAPSHOT/config.json" --checkpoint-dir "$SNAPSHOT"
"$BUILD/exl3_gemv_test"
"$BUILD/glm_loop_projection_check" "$SNAPSHOT"
```

The projection check reads layer 26, checks the first output block against
a CPU oracle and compares row prefixes bitwise. The timing loop cycles
through copies of the projection spanning at least 128 MiB. The pair
timing repeats one matrix with separate storage to isolate launch and
occupancy effects. The CUDA tests check independent scales and codes.
Pass `--xylolabs` to `glm_loop_expert_check` with the same route input
described below to compare the two expert layouts. This uses synthetic
tiles and reports logical bytes, excluding activation traffic and scales.
The check gives gate and up different rotated inputs. It compares sampled
visits against a padded launch that forces the generic pipeline. With
`--xylolabs`, provide a chunk of at least 16 rows to exercise all widths
through 16 against a 17-row reference. The four-bit test uses nine rows
as its reference.

On Xylolabs with split QKV-A, the FFN reduction overlaps the next
layer’s QKV-A and indexer reads. A second prefetch window stages Q-B
during the quarter gather. The replicated path keeps Q-B in the first
window. Both paths respect `engine.l2_prefetch`.

During captured split decode through eight rows, the second visit
skips prefetching the indexer whose list it reuses. The quarter gather
and the two reductions allow the following normalization kernels to
read their immutable scale vectors early. Each kernel waits for the
collective before reading activations. The quarter norm reduces the Q
and KV channels side by side, preserving the order of additions within
each channel group. The CUDA tests `dsa_glm_quarter_norm_matches_contiguous`
and `dsa_select_decode_dense_prefix` check the norm and selected IDs.
The four-group case in `exl3_gemv_test` replays one paired projection
graph with changing positions, including padding and mixed contexts.

### Precision of the routed sum

Keep each rank’s routed down outputs in FP32 through weighting and
accumulation. A rounding test on the Xylolabs template at `bd78b317`
inserted an FP16 or BF16 round trip just before the weighted sum on
every routed prefill visit. All later operations used the usual precision.
This isolates the effect of the extra rounding, including any changes to
subsequent expert choices.

For each of 20 cold requests, compare all 154,880 target logits at the
last prompt position. Use KL from the unchanged distribution to the
rounded distribution at temperature 1. Total variation is half the sum
of absolute differences in token probabilities.

| Round trip | Greedy changes | Mean KL (nats) | Worst KL (nats) | Worst total variation |
|---|---:|---:|---:|---:|
| FP16 | 1/20 | 0.008966 | 0.072004 | 0.184585 |
| BF16 | 0/20 | 0.023212 | 0.149975 | 0.243223 |

The ten length probes used `serve_prefill_probe.py` with seed 7, tag
`glm54loss` and targets 512, 2048, 4096, 128, 256, 384, 768, 1024, 1536
and 640. For the remaining ten, prepend `Reference glm54loss-CLASS-I. `
to prompts 0 and 1 of each of chat, JSON, math, code and prose from
`serve_load.py`, using the lowercase class name and zero-based index.
Match prompt hashes and final chunk sizes. Exclude calibration requests.
These measurements describe next-token distributions on the listed
inputs. They do not measure task accuracy or speed with reduced storage.

## Execution order

| Steps | Physical weights | Attention history |
|---|---|---|
| 0–25 | 0–25 | ordinary sparse causal |
| 26–53 | 26–53 | first bank, save the selection at each of seven indexers |
| 54–81 | 26–53 | saved selection plus the latest 128 second-visit tokens |
| 82–105 | 54–77 | ordinary sparse causal |

The [reference loop](https://github.com/huggingface/transformers/blob/253bd4a79290501c0b8872347e2ce5a15a237566/src/transformers/models/glm_loop/modeling_glm_loop.py)
uses two independent gates. At the start of each visit to the repeated
region, finish the pending residual addition, save the input and evaluate
the gate on its RMS-normalized rows. Finish the last residual before
blending the saved input with the region output. Reductions use FP32.
The native recipe keeps BF16 rounding at the normalization, linear output,
sigmoid and blend boundaries.

The decode graph allows dependent kernels to start as the preceding grid
drains. Each DGPP kernel calls `dgpp_pdl_wait()` before consuming its
inputs. This orders producer and consumer grids without blocking the host.
A kernel may stage immutable weights in registers before that wait only
under the preamble contract in `kernels/pdl.cuh`. Check new kernels with
`python3 tests/python/pdl_wait_audit.py`.

Each physical layer owns one weight set and one graph expert table.
Repeated layers have adjacent cache banks. A second block table maps
logical positions beyond the first bank to the second bank for each
request. Both lists enter a single softmax. They may contain the same
position in two different banks. The second visit skips the indexer.
A bank of saved selections covers four consecutive layers and keeps
separate row offsets for grouped requests.

## Weight traffic

* The 4-bit EXL3 gate and up projections share their input scale vector.
  The loader reads both TP slices together. Each rank owns 512 intermediate
  channels of each routed expert, with the down projection split consistently.
  Both projections share the same rotated activation for prefill and
  decode. In decode, one kernel folds eight routed outputs in FP32 and
  adds the separate shared MLP output. It skips padded slots.
  The routed kernels sort slots by expert. A run of equal IDs reuses one
  stream of weight tiles across all its tokens. With four ranks the down
  matrix has only four 128-column input windows. For this geometry and up
  to eight tokens the kernel rotates through two shared-memory stages
  (25,088 bytes per block). Gate/up has 48 input windows and uses four
  stages for one or two tokens and eight stages for larger verify graphs.
  These settings change buffering only. They preserve accumulation order.
* Six- and seven-bit signed projection codes widen to bytes once, with the
  original scale per 128 columns. For one to sixteen rows, apply the signed
  Walsh transform to the activation and accumulate the dot product in FP32.
  The narrow MLP rotates its input once. Paired warps evaluate gate and up
  in the same block and apply SwiGLU without writing two temporary rows.
  Wider prefill expands one matrix at a time into reusable BF16 scratch.
  The dense MLP keeps short prompt spans on the same path when grouped.
  Expanded projections use a fixed accumulation order across batch sizes.
* KV-B and the indexer use BF16 expansions. The vocabulary head uses its
  own unrotated encoding. Each rank holds a vocabulary shard.
* The decode walk issues L2 prefetches for the router during the attention
  reduction and for the following layer's projections during the FFN
  reduction. The transition after the first visit to layer 53 targets
  layer 26. Absorbed attention and output projection weights have a
  separate window during attention. Prefetching can displace useful
  lines or compete for bandwidth. Check a trace and a disabled control
  before attributing a performance gain to it.

## Diagnostics

Build the targets in the same CUDA release build directory as the server.

```sh
cmake --build build-hy-release -j4 --target dgpp_serve_app glm_dsa_bind_check glm_loop_projection_check dsa_test glm_moe_test
build-hy-release/glm_dsa_bind_check --config "$SNAPSHOT/config.json" --checkpoint-dir "$SNAPSHOT"
build-hy-release/glm_loop_projection_check "$SNAPSHOT"
DGPP_TEST_FILTER=glm_loop build-hy-release/dsa_test
DGPP_TEST_FILTER=moe_exl3_routed_only build-hy-release/glm_moe_test
```

The projection check reads layer 26 and compares against a CPU plane
decoder for four distinct rows. It also checks row independence and the
difference from multiplying BF16 expansions. Effective GB/s counts code
and scale bytes per projection divided by event time. This is a useful
payload rate. Hardware counters are needed for a DRAM saturation claim.

Use `scripts/glm_loop_probe.py --long` against a running endpoint to save
JSON lines for fixed prefixes. Use `--compare FILE1 FILE2` to check first
token text and log probability between builds. Top alternatives returned
by the API cannot establish full-vocabulary KL. Do a separate held-out
teacher-forced evaluation before making accuracy claims.

For a rank-zero CUDA node trace, use the cluster launcher's
`--head-wrap` with `nsys profile -t cuda --cuda-graph-trace=node`.
Run a single-request decode burst and stop the test deployment cleanly.
Use `scripts/nsys_step_breakdown.py REPORT.nsys-rep --marker extend_tables`
to export SQLite and inspect kernel times. Then run
`python3 scripts/glm_loop_trace.py REPORT.sqlite`. The latter accepts
only windows with the expected visit and gate counts. Overlap measures
the union of intersecting kernel intervals. It cannot show whether the
prefetched lines survived in L2. Use the campaign in
[benchmarks.md](benchmarks.md) for publishable serving measurements.

### Profiling single-request DFlash2 verification

For an adaptive Xylolabs run, use the single-request confidence scheduling settings below and record rank zero with CUDA graph node
tracing. To include routed weight traffic, set `DGPP_GLM_VERIFY_ROUTES`
on the same process, using a fresh private path. Capture several requests
so the trace contains a distinct sequence of verification widths. Keep
the route file and profiler exports outside the repository.

```sh
nsys export --type sqlite -o REPORT.sqlite REPORT.nsys-rep
python3 scripts/glm_loop_profile.py REPORT.sqlite --xylo-routes "$ROUTES"
```

Omit `--xylo-routes` for timing alone. The tool measures time between
successive speculative commits. It handles both the screened draft
head and the full seven-row draft projection. It checks for a single target head,
103 routed visits in each projection, both loop gates and blends, and
seven saved selections. It excludes passes crossing prefill. Simultaneous
prefetch and foreground work count once under the foreground kernel.
A gap means no traced kernel was running on this rank. It can include
copies, host work and waits. The linear fit estimates the scheduler's
base and marginal row costs under profiling. Test changes separately
with tracing and route collection disabled.

The optional route analysis requires NumPy. It matches the sequence
of widths to exactly one contiguous region of the route file, including
the widths of passes crossing request boundaries for alignment. Use
only matching captures. It counts distinct experts once per visit across
all rows and uses the checkpoint bit widths for each projection. The
reported GB/s divides code bytes by kernel time. Scale vectors, cache
effects, repeated transactions and other traffic are outside that
estimate. Use a separate run with `engine.l2_prefetch` disabled to
measure the net benefit of prefetch.

### Whole-pass replay

Use `scripts/glm_loop_system.py` to compare changes to the verification
strategy and distribution of expert weights. Supply the matching trace
and route file from the profiling procedure above. For a broader workload,
also record an independent route file with the same template and specify
the pass count at the end of its training prompts.

```sh
python3 scripts/glm_loop_system.py REPORT.sqlite "$ROUTES"
python3 scripts/glm_loop_system.py REPORT.sqlite "$ROUTES" --panel "$PANEL" --train-passes "$TRAIN_PASSES"
```

Use split QKV-A for this study. The first command partitions the time
between commits at draft publication,
the first and second gate starts, and the final blend start. The tail
includes the final blend. Expert and communication shares cross these
phases and must not be added to them. Collective time includes waiting for
other ranks. The split target uses 320 collective kernels. After the
embedding exchange, each of the 106 visits gathers QKV-A and reduces
the attention and FFN outputs. Sampling closes the sequence. The
separate raw communication durations include any coincident prefetch.
The second command applies mean times by width from the
profiled run to the new routes. This approximation ignores changes in
context length, expert reuse at a given width, and profiler overhead.

The oracle rounds each committed prefix up to a captured even width.
It knows the outcome in advance. The two practical policies use only
draft confidence before the verifier runs. They can shorten existing
proposals and cannot recover unobserved longer ones. The fitted policy
learns prefix survival on the training prompts. The cost of a token
comes from that same training set. Compare their estimated rates on the
remaining prompts. Changes to future anchors, termination and discarded
tokens at request limits require live validation. The alternative leaf
calculation assumes an ideal correction replacing the last proposal
on every pass. The selective variant compares each position’s estimated
first failure probability with the probability of accepting the entire
chain. It branches at the largest of these failure probabilities only
if that would beat the full chain. The trace has no sibling logits, so
this gives the sibling credit whenever the predicted position is right.
Real trees need branch-specific attention and KV handling.

The placement comparison distributes experts by ID modulo the group
count. Each group tensor-shards its weights among its ranks. It charges
each visit at the busiest group's per-rank code bytes, without dispatch,
return traffic or any advantage from larger local matrix shapes. It
measures load imbalance for this placement only. Distinct experts count
once per visit even when several proposals select them.

## Decode bandwidth budget

Run `python3 scripts/glm_loop_trace.py --weights --split --output-bits 6` for a breakdown by
matrix family. At TP4 with the template's weight formats, a single row
touches about 9.71 GiB of active matrices per rank per step if each
matrix is read once per visit. This includes the eight selected experts
per MoE layer and counts each KV-B slab once. The second visit reuses
the allocation but streams its weights again.

At 30 steps per second the logical weight rate alone would be 313 GB/s
per Spark, before reading KV history. Compare this with measured sustained
bandwidth when setting a target. Prefetch changes when the reads occur.
The weight budget counts logical matrix bytes. Its predictions omit
the effect of memory transactions, L2 reuse and the cost of decoding codes.

## Choosing an attention mode

The four-Spark template selects `glm54-split-o6`. The general engine default
is `checkpoint`. Set `engine.attention_weights` in the deployment or pass the corresponding
`--attention-weights` argument to the server on every rank.

| Mode | First projection (QKV-A) | O projection storage | Active weights per rank |
|---|---|---|---:|
| `checkpoint` | replicated | widened byte | 11.54 GiB |
| `glm54-split` | quarter per rank | widened byte | 10.33 GiB |
| `glm54-split-o6` | quarter per rank | exact 6-bit codes | 9.71 GiB |
| `glm54-split-o5` | quarter per rank | lossy 5-bit | 9.40 GiB |
| `glm54-split-o4` | quarter per rank | lossy 4-bit | 9.09 GiB |
| `glm54-o4` | replicated | lossy 4-bit | 10.30 GiB |

These figures refer to one live row on the single-row decode graph.
Reproduce them with `scripts/glm_loop_trace.py --weights` and the relevant
`--split` and `--output-bits 4|5|6|8` flags.

Split modes require TP4, two network lanes, graph decode and write or
flag transport. On graphs with one to sixteen rows each rank reads 656 of 2,624
QKV-A rows, writing its result into the attention output stage. A
four-way gather publishes the slices before normalization and RoPE.
RMSNorm addresses the rank-major slices directly. RoPE reads the last
64 elements of each row of the final slice with a stride of 656.
The O projection reuses that stage after QKV-A's last consumer. The graph
reserves one extra collective per visit. Wider batches and eager
execution still use the replicated matrix. All ranks retain the full
QKV-A weights for prefill.

The compact O layouts apply to all visits and both prefill and decode.
They change the private resident copy after loading, leaving the downloaded
checkpoint and on-disk resident images intact. They reduce bytes read per
token while retaining the original allocation. O6 repacks the original
integers. O5 and O4 search 17 candidate scales per 128 codes to minimize
squared error in the rotated coordinates. These are experimental runtime
requantizations. The published pack's accuracy metrics do not cover them.

### Matched probes

Build one panel against the original checkpoint serving path, then run
the replay and comparison against each candidate. Use fresh output paths.

```sh
python3 scripts/glm_loop_quality.py --build > "$BASE_PANEL"
python3 scripts/glm_loop_quality.py --replay "$BASE_PANEL" > "$CANDIDATE_PANEL"
python3 scripts/glm_loop_quality.py --compare "$BASE_PANEL" "$CANDIDATE_PANEL"
```

Use matching cold cache state, prefill chunk sizes and request order.
The panel probes the first prediction after each fixed text prefix.
This checks prefill and the O weights. Single-row sharding runs on
subsequent decode steps, so also compare multi-token greedy completions
with their displayed log probabilities. Save the output of
`python3 scripts/glm_loop_quality.py --decode` for each build and
compare the files with `cmp`. Top-five text alternatives omit
the tail and can merge tokens with the same display text. Neither probe
establishes full-vocabulary KL or held-out BF16 fidelity.

## Serving with DFlash2

Both GLM-5.4 DFlash2 templates serve up to eight active requests on
four ranks. The 81,920 KV positions are shared across active requests.
With full admission, eight default 8,192-token output reservations
leave 16,384 positions for prompts, rounding and speculative lookahead.
Longer requests can queue until sufficient blocks are available.
Use `cluster_glm-5.4_exl3-4.00bpw-v2_w4_dflash2.example.json` for HawkBearPig or
`cluster_glm-5.4_exl3-3.0bpw_w4.example.json` for Xylolabs. All nodes must resolve the drafter's config and
weight shard. Use a complete Hub snapshot or set `engine.dflash_model` to
a directory with those two files at the same path on each rank.
Keep `mtp` false and graph decode enabled. The example converts query-block
projections to FP8 at load and retains BF16 context projections. The draft
activations use 64-wide attention with a 2,048-token sliding window.

The GLM checkpoint numbers completed visits. Map 82, 88, 94, 100, 106
to post-visit indices 81, 87, 93, 99, 105. The first tap follows the
second loop blend and the last precedes the target's final normalization.
The drafter's five BF16 K/V pairs share the target block table. They use
3,840 additional bytes per physical token per rank. Prefix copies include
all ten planes. Rejection advances the committed position only through
the accepted prefix. The next block overwrites speculative draft slots
and causal verification cannot attend to later target positions.

The selector takes the top 16 candidates from each position. The 2-bit
screen selects up to 16 vocabulary blocks per rank per position for BF16
rescoring. These are separate limits. The single-request path skips the
unused anchor in both projection and candidate exchange. The verifier
always keeps the full target vocabulary. Set `draft_head` to `exact`
and `dflash_weights` to `checkpoint` for the BF16 reference.
`DGPP_GLM_GROUP_RESCORE=1` opts into grouping up to three repeated
vocabulary blocks per read in the seven-row BF16 rescore. Keep it off by
default. The initial GPU check found that staging more activation rows
outweighed the saved reads. The optional fourth argument to
`glm_loop_screen_check` writes binary top-16 IDs and scores at cap 16
for a bytewise comparison between runs.

The templates set `engine.max_concurrency` to 8. The drafter processes
one eight-row block per slot in parallel. The target uses the confidence
schedule to select a prefix of 1, 3, 5 or 7 proposals per slot. The
anchor adds one verification row. The schedule limits the batch to
16 verification rows so that split QKV-A and compressed projections
stay on their native decode paths.

| Graph slots | Draft rows | Maximum proposals per slot | Maximum verification rows |
| ---: | ---: | ---: | ---: |
| 1 | 8 | 7 | 8 |
| 2 | 16 | 7 | 16 |
| 3 | 24 | 3 | 12 |
| 4 | 32 | 3 | 16 |
| 6 | 48 | 1 | 12 |
| 8 | 64 | 1 | 16 |

The scheduler selects a graph covering all occupied slot indices.
Five contiguous slots use the six-slot graph and seven use the
eight-slot graph. Every accepted proposal passes target verification.

For a plain greedy request running alone, the Xylolabs EXL3
template uses a request-local rate to choose the graph. With
the example's 14 ms row cost the initial estimate is 0.025 tokens/ms.
Each pass moves the estimate one eighth of the way toward the tokens
committed divided by the modeled time of that pass. The configured
rate remains a floor for decisions. The scheduler converts each FP8
DFlash2 confidence logit `z` to `0.85 * z - 0.30` before estimating prefix
survival. This fit used conditional draft matches on 15 greedy prompts
with the 16-block head screen. It affects graph selection only. The
original scores and the target verification rule stay intact.

The scheduler keeps the smallest graph that can finish the remaining
output and all cheaper options. For example, three tokens left can use
a two-row or four-row graph. This policy requires adaptive best-option
scheduling with the four depths above. The current position, remaining
output budget and seven draft positions must fit within 16,384 tokens
on the split QKV-A template. Other eligible graph configurations retain
the 2,048-token dense prefix limit. A large requested output limit can
therefore keep a short prompt on the ordinary schedule. A request that has
shared a decode step keeps the ordinary schedule as the batch drains.
Sampling, penalties, grammar, log-probability requests and explicit
depth hooks also retain their usual paths.

The initial prefill budget and idle floor are 1,024 tokens. This lets a
burst of short prompts share one prefill pass. For a single-request
confidence scheduling study, copy the template and set
`max_concurrency` to 1. To study a fixed verification budget instead,
remove the `mtp_schedule*` keys and set `dflash_batch_rows` to 16.

The 65,536-token English/code head below remains an offline experiment.

To check a change, use identical prefill shapes and identical checkpoint,
KV and projection settings. Run the first command on plain decode and the
second on speculative decode. Store the panel privately outside the tree.

```sh
python3 scripts/glm_loop_spec_check.py "$PRIVATE/panel.json" --record
python3 scripts/glm_loop_spec_check.py "$PRIVATE/panel.json" --logprob-atol 0.0001
```

For a second panel independent of the offline study prompts, repeat both
commands with `--transfer` and a fresh filename. Add `--tokens 192` when
recording. Replay reads the stored length. Compare the same prompt order
with zero cached tokens. Keep the first panel separate from the second.

Token identity is exact. The optional tolerance applies only to returned
log probabilities, which can vary with reduction shape. These checks
exercise greedy decoding. They do not establish sampled distribution
parity or sustained throughput.

## Sizing DFlash2 verification

[Red Hat](https://huggingface.co/RedHatAI/GLM-5.4-DFlash2)
and [Inferact](https://huggingface.co/Inferact/GLM-5.4-DFlash2)
publish the same BF16 model (LFS SHA-256
`be3a4dae6ebc91356f2a98324f77bbd9924c7a2f7bb0856f712a16d5908be678`).
[Kindling](https://huggingface.co/kindlingai/glm-5.4-dflash2-exlr8-k4)
packs the projections as EXLR8 K4 and aligns them to its own verifier.
All three use eight rows, including the anchor. The vocab file in K4
contains feature fusion, norms and candidate selection. Neither format
contains a standalone language head.

For a diagnostic run, set `--head-wrap 'env DGPP_GLM_LOOP_ROUTES=/absolute/private/path'`
on the cluster launcher. Use a fresh file in a private directory. Route
IDs depend on the prompt. The hook synchronizes rank zero and appends
one line per eager prefill chunk, including warmup. Each line starts with
the row count followed by 103 visits × rows × 8 expert IDs in that order.
Use one request at a time. Replay generated continuations with their
original prompts and one output token. Select only the lines appended
during each request, checking for one complete chunk, zero cached tokens,
and the expected token count after retokenization. Exclude warmup,
padding, multi-request batches and chunk crossings. For example, with
at least 160 generated positions in every selected line, run

```sh
python3 scripts/glm_loop_verify.py selected.routes --tail 160 --scenario coding --draft-bits 8
python3 scripts/glm_loop_verify.py selected.routes --tail 160 --scenario reasoning --draft-bits 16 --split
```

To isolate the routed kernels, feed one complete trace line of at least
eight rows to the single-GPU replay tool.

```sh
cmake --build build-hy-release --target glm_loop_expert_check
head -n 1 selected.routes | build-hy-release/glm_loop_expert_check
```

It times the last 1, 2, 4, 6 and 8 rows separately. Each time is the
median of seven CUDA event intervals covering 103 visits with synthetic
four-bit matrices and precomputed route order. The two projections use
independent synthetic inputs. At five visits per width it compares both
outputs byte for byte against the generic kernel with padding out to
nine tokens. Run on an idle GPU. The times exclude routing, activation
rotations outside the projections, the shared expert and communication.

The read control scans just the packed gate and up tiles, using the same
sorted list of distinct experts at each visit. It writes a small checksum
to keep the loads live. A 6144 × 512 matrix at four bits takes 1.5 MiB, so
both rates count 3 MiB per distinct expert per visit. Repeated IDs within
a visit count once. Compare the two times at the same width on the same
trace. The control uses a different grid and excludes activation traffic,
scales, decoding and math. Logical GB/s can include cache hits because
the replay reuses a synthetic expert table across visits. Measuring actual
DRAM traffic requires hardware counters.

`glm_loop_verify.py` slides contiguous windows inside each sequence. Each visit pays
once per distinct routed expert under ideal reuse. Each row still pays
all eight experts' multiply-adds. The two loop visits pay separately.
Target GiB assumes one read per active matrix, including a full target
head. The default models replicated QKV-A for multiple rows. `--split`
models the sharded graph path through eight rows.
Routed GFLOP counts useful expert math only. Tile padding, unpacking,
attention, cache traffic, scratch, collectives and synchronization need
separate profiling. In particular, above eight rows, expanding all rotated
projections adds about 23.87 GiB of logical BF16 stores and loads per
rank before cache effects. This follows from four bytes per element of
QKV-A, Q-B, O and the three dense/shared projections over all visits.

The optional draft estimate counts one full block plus one context update
with DGPP's existing TP4 layout, replicated feature and convolution
projections, BF16 context K/V and a BF16 proposal head. It omits small
scales, norms and sparse codebook lookups. `--draft-vocab 65536` models a
balanced proposal shortlist with global token IDs retained. Verification
always uses all 154,880 IDs. Use `--draft-gib` for measured draft reads.

The bandwidth column divides logical bytes by the time allowed at the
requested token rate. Expected tokens equal one plus the sum of the
accepted-prefix probabilities. The coding and reasoning scenarios use
SPEED-Bench and chat uses MT-Bench from the linked BF16 card. Shorter
windows truncate a full seven-proposal block. Changing the noncausal
draft block itself can change predictions. Replace these assumptions with
`--survival` and seven local probabilities once available. Prefill replay
of successful continuations cannot capture rejected suffixes, which also
consume compute and may route differently.

### Testing second-visit prefetch

Set `DGPP_GLM_EXPERT_PREFETCH` in the environment of `scripts/dgpp-cluster up`
to test this experiment on all ranks. Leave it unset or use `off` for the
control. The captured TP4 decode path supports one to sixteen rows with
resident weights and the light, load-based L2 prefetcher.

| Setting | Prefetch starts | Gate and up per repeated layer per rank |
|---|---|---:|
| `attention2` | Before absorbed attention | 6 MiB |
| `attention4` | Before absorbed attention | 12 MiB |
| `fold2` | After the router weight prefetch, alongside the attention reduction | 6 MiB |
| `fold4` | After the router weight prefetch, alongside the attention reduction | 12 MiB |

Each of layers 26 through 53 keeps a separate list of the highest total
first-visit router weights across active rows. A side stream reads the
corresponding four-bit tiles on the second visit. The second router
selects its usual eight experts. Predicted hits move to the front of the
sorted work queue as complete runs. The output slots and accumulation
order stay fixed. Misses cost extra bandwidth. No prediction determines
which tokens to accept. The prefetcher rejoins at the end of the walk.

Check the mode in every rank's startup log. Use the same binary, prompts,
prefill shapes and scheduler across trials. Compare the greedy panels,
pass counts, verification depth histogram and acceptance before timing.
The `glm_loop_expert_prefetch` case in `glm_moe_test` exercises ranking,
ties, unused predictions, missed experts, duplicate routes and padding.
The `glm_loop_expert_prefetch_output` case compares the FP32 expert sum
byte for byte. Keep this experiment off by default. The initial greedy
panels showed no clear decode gain with two predictions during attention
or with two or four predictions during the reduction. These trials include
ranking and slot reordering and do not isolate the cost of either operation.

### Predicting expert traffic during verification

Use the single-request confidence scheduling settings above with greedy prompts. To include
rejected proposals, add `--head-wrap 'env DGPP_GLM_VERIFY_ROUTES=/absolute/private/path'`
to the launcher. Use a fresh path in a private directory. This diagnostic
adds kernel nodes on rank zero and writes input-dependent routing data.
Do not use the resulting run for performance measurements.

Record the file length in bytes before the first panel (zero for a missing
file), between panels, and after the transfer panel. Pass those offsets to
the NumPy analysis tool. Keep the panels separate by prompt.

```sh
python3 scripts/glm_loop_predict.py "$PRIVATE/replay" --begin "$START" --split "$MID" --end "$END"
```

Each little-endian record begins with four int32 fields (rows, committed
rows including the anchor, routed visits, experts per row), int64 start
position and seven FP32 draft confidence logits from before verification.
Each routed visit stores [rows, 8] int32 IDs followed by FP32 router weights
in the same shape. Both visits to the loop have distinct records within
the pass. The final pass can commit beyond a request's output limit.

The address study estimates hits before accounting for eviction. It uses
the previous committed row only for contiguous positions. The loop study
uses first-visit routing weights summed across rows to predict second-visit
expert IDs. The sorted variant takes the lowest IDs among the eight
highest-scoring experts to favor early consumption. `first_six` is the
fraction of predictions found among the first six distinct experts in
ascending slot order. Their gate/up tiles occupy 18 MiB. This measures
locality only. The suffix study counts an expert once per visit across the
retained rows. The oracle knows the future verdict. The fitted models see
only draft confidence, position within the proposal and optionally the
first few router outputs. A smaller Brier score means a smaller mean
squared error in predicting whether each prefix survives.

The cost estimate credits avoided packed expert reads after the decision
and charges for lost committed rows. The defaults assume 230 logical GB/s
and 32 ms per replacement token. Positive net time means a modeled saving.
It excludes graph switching, prediction
work, changes to subsequent drafts, and savings outside routed weights.
It is a screening estimate for greedy decoding. Never skip an expert on
a retained row or use these decisions to select sampled draws.

### Comparing proposal heads offline

Build the English/code shortlist with the target model's tokenizer. The
builder preserves the byte alphabet, added tokens, digits, syntax and
punctuation, then fills remaining rows by ASCII merge rank. The resulting
file has a BF16 matrix and a sorted int32 draft-to-target map. It is a
separate proposal artifact. Never replace the target head with this file.

```sh
python tools/glm_loop_head.py "$SNAPSHOT" "$PRIVATE/en-code.safetensors"
cmake --build "$BUILD" --target glm_loop_screen_check
python tools/glm_loop_draft.py "$SNAPSHOT" "$DRAFT/model.safetensors" \
  "$PRIVATE/selected" "$PRIVATE/en-code.safetensors" --tail 80 --step 2 \
  --export "$PRIVATE" --screen "$BUILD/glm_loop_screen_check"
```

Use a private directory. The opt-in rank-zero prefill hook
`DGPP_GLM_LOOP_FEATURES` appends **prompt IDs and hidden states** in binary
form. Each record has an int32 row count, int64 token IDs, and five BF16
arrays of shape [rows, 6144] at completed visits 82 through 106 in steps
of six, after any loop blend and before the final norm. Record byte offsets
immediately before and after each single-request replay, retaining only
uncached single chunks with the expected length. Concatenate these ranges
to make the selected file. Exclude warmup and mixed prefill. Pass the
generated tail length after checking tokenization. Export writes raw model
weights, draft activations and candidate IDs. Keep all artifacts private.

The CPU reference uses PyTorch and safetensors. Each anchor has access
only to the earlier context and its own masked block. Seven greedy
predictions use the checkpoint's predecessor/successor correction.
`--simulate-fp8` round-trips the TP4 query-block and MLP weights through
block E4M3 and keeps context K/V BF16. This models weight error only.
The CUDA screen check collects ordered candidate blocks at the largest
cap. Smaller caps use prefixes of those per-rank lists. The CPU rescoring
uses the original BF16 rows with FP32 accumulation. Report top-16 recall,
agreement after candidate selection, and one plus the matching prefix of
the replayed continuation. The latter is an offline proxy. Overlapping
anchors are correlated and real rejection changes which anchors occur.
Block counts distinguish per-position rescoring from the union of blocks
across positions. That union is a lower bound on reads because the optional
grouped kernel shares a block across at most three rows. MiB estimates cover payloads
only, excluding metadata, cache effects and additional transactions.

For the full head at cap 16 the study also compares predicted and observed
prefix survival. It uses the selected token's softmax mass after the
predecessor correction. The threshold sweep selects the graph with the
largest sum of survival probabilities minus threshold times depth. It
charges the anchor row once and credits only consecutive matches. Its
modeled costs assume fixed thresholds and the example's base and row
times. Live runs can change the threshold and visit different anchors.
