# Profiling Spark collectives and tuning resident kernels

Use this offline diagnostic to select candidates for a full serving campaign.
Decode has first priority. Measure cold prefill separately and reject decode
gains that cause unacceptable prefill regressions. Keep production settings
unchanged until an uninstrumented candidate passes the serving gates.

The policy definitions describe the weight format, projections and kernel
geometry. The first model adapter is `ergo_forward_check`. It binds the
policies to the model's local tensor shapes and reuses the weights, KV
allocation and fabric across trials. The shared reader works on the trial
records, independently of the model. A new adapter must check that the
requested kernels are active for its workload.

## What the search covers

The first resident adapter explores seven controls. It holds the model, quantized
weights, tensor layout, world, collective path, KV format and draft settings
fixed. A result is specific to that combination and the prompts used.

| Scope | What varies | What remains fixed |
|---|---|---|
| Decode prefetch | Attention, feed-forward and in-layer rates, boundary budget in MiB | Window placement, merge, load instruction, full-rate layout and L2 persistence |
| EXL3 expert products | Slot up and down stage caps, grouped wide tile threshold | Per-width specialization rules, thread layout, dense products, attention and output head kernels |
| Communication | The real collectives run during each trial | Exchange algorithm, flag transport, lane placement, pacing and bulk depth |
| Serving | Number of live decoders is a workload input | Draft strategy, graph families, KV memory, prefix cache, chunk and admission policies |

A manual serving change can alter several of the fixed choices together.
For instance, the [activation exchange measurements](../ergo_plan.md#73-the-activation-exchange-measured)
compare different communication algorithms and chunk sizes. The resident
sweep cannot discover that change. Compare such choices in separate worlds.
Include long contexts, multiple text classes, concurrent requests and mixed
arrivals before relying on a policy for serving. Use the normal quality
checks when a change can affect arithmetic or verification. A matching
token sequence on a few prompts only verifies those prompts.

## Running the bounded search

`scripts/spark_search.py` plans the four grids and two confirmation runs
for the EXL3 activation exchange adapter. Build `ergo_forward_check`.
Provide two different token-ID files for decode and two for prefill.
Each file contains comma-separated integers from the target tokenizer.
Use a long enough prefill prompt to exercise the deployed chunk size.
The block drafter's snapshot must be at the same path on each rank.

```sh
export DGPP_BUILD_DIR="$PWD/build-release"
plan=(python3 scripts/spark_search.py
  --config deploy/cluster_ergo_exl3-3.08bpw_w4.example.json
  --draft-dir "$DRAFT_DIR"
  --decode-ids "$SHORT_IDS" "$OTHER_SHORT_IDS"
  --prefill-ids "$LONG_IDS" "$OTHER_LONG_IDS"
  --out "$OUT")
"${plan[@]}"
```

The default invocation prints a plan without launching any ranks. It
takes the slot count, KV capacity and format, prefill chunk, transport,
draft schedule and lookup settings from the template. Its current scope
is greedy generation with the default prefetch controls. Pass no
`--draft-dir` for plain decode. The adapter cannot reproduce every possible
engine override. Verify the resolved arguments against the target serving
log, particularly the draft snapshot and batch shapes.

Reserve the fabric, stop serving, finish all builds and choose a fresh
output directory before running the search. The command sets the
zero-swap scope for the sweep processes. It never stops or starts a server.

```sh
"${plan[@]}" --run
"${plan[@]}" --review
```

The default screen is deliberately short. It runs six steps at one and
at the maximum number of live requests, and one live request for the
grouped prefill screen. It tests the highest-ranked alternative from
each grid, including a runner-up when the control leads. It deduplicates
the three decode alternatives, then measures them together between
controls. The grouped finalist has its own control pair. Confirmation
doubles the steps, adds C2 where possible and runs three repetitions
per concurrency on held-out prompts. Use `--steps` and `--rounds` to
increase the budget. There are six model loads, 50 discovery visits per
round and at most eight confirmation visits. Exact ties remain in the
rankings. A bounded confirmation can leave other close settings untested.

The run writes `audit.json`. Review reads the original rank logs again,
reconstructs the planned finalists and checks the source revision,
binary, options, prompt digests and work. A review launches no ranks.
Keep the results untracked. Restore the original deployment after the
reserved work. For published rows use the [serving campaign](../benchmarks.md#workload-and-timing)
on an as-shipped deployment.

## Checking a serving policy

Speculative scheduling can change the number of verified rows for the
same answer. Bulk transport and chunk size change the work of a prefill
pass. Use a separate server per policy to measure these effects.

```sh
check=(python3 scripts/spark_serving.py
  --config deploy/cluster_ergo_exl3-3.08bpw_w4.example.json
  --resident "$OUT" --out "$SERVING_OUT"
  --bin "$CANDIDATE_BINARY" --reference-bin "$ORIGINAL_BINARY")
"${check[@]}"
```

The default command prints the plan. Use `--run` only on a reserved idle
fabric without a running server or build, with a fresh output directory.
Restore production after the reserved work. Use `--review` to rescore the
logs and print the audit as JSON. `--run --resume` reuses completed boots
with the same plan and executable hashes. Investigate incomplete or
invalid results before retrying. Archive the failed boot outside the
run directory before resuming.

Budget for two control boots plus one per distinct alternative during
screening. Confirmation takes two control boots, up to `--finalists`
challenger boots and two more boots if using a reference executable.
For example, 23 alternatives with four finalists and a reference require
25 short boots and eight longer ones. If chunk sizes reach confirmation,
add one idle-arrival boot per such finalist and two controls. Time one
boot of each type, including weight loading, warmup and teardown, before
estimating a reservation.
The full serving campaign needs a separate time allowance. Increasing
the resident grid only adds server boots if it contributes additional
distinct finalists.

### Which choices to explore

| Lever | Reason to include or hold fixed |
|---|---|
| Verify cost and depth | Vary marginal row cost, minimum depth, number of depth choices, adaptive rate, per-request decisions and the best-option rule. Test a combined cost and depth change. Per-request verification needs minimum depth zero. Compare minimum depths zero and one with shared batch verification. Row cost changes the reservation rate even with a fixed base cost. |
| Prefetch and expert products | Carry the highest-ranked alternative per resident grid and other concurrency winners into serving. Include disabled prefetch, separate launches and different ways of reading the lines. A memory-only test misses the overlap with the NIC. |
| Bulk transport | Test pacing above and below the two-port setup's derived rate, a larger in-flight window and their combination. The bus clamps the nominal eight stripes to 16 for paired 32-slot segments on four ranks. Test 24 to exercise a different window. Revisit the rates if the topology changes. Keep the latency transport and physical fabric fixed. |
| Prefill | Test 1,024 and 4,096 rows around 2,048, with the corresponding idle floor. Keep the pool fixed and check each memory plan. A faster cold request can delay an arrival. |
| Memory and output contract | Preserve the checkpoint, weights, FP8 KV budget, slot count, prefix cache, activation placement and draft pack. Reducing the pool changes the supported context. Changes to arithmetic or placement require separate quality and capacity checks. |
| Context lookup and sampling | Short greedy prompts give no evidence about matches beyond the draft window or the acceptance of sampled proposals. Hold those controls fixed until testing long-distance repetition and a multi-seed sampled corpus. |
| Queues | Hold admission policy and arrival pattern fixed. Mixed latency can veto a change. A new scheduler needs an arrival-rate study. |

Reject invalid comparisons for a failed memory plan, incorrect graph,
nonmatching work, changed greedy answer or broken rank agreement.
Budget limits have a different meaning. Discovery keeps every valid
measurement. `discovery.json` distinguishes candidates awaiting retest
from those with a changed transcript. Untested configurations may still
be faster. Interactions between a draft schedule and a particular kernel
can require a joint trial.

### How to interpret the result

Screen on code and chat at C1 and C4 and two cold prefill lengths.
Within a concurrency the score is the geometric mean of per-class median
engine decode rates. Minimize the worst percentage loss to the best rate
at each concurrency. Rank cold prefill separately across lengths. The
default budget allows four retests. The best decode and prefill
alternatives go first, followed by concurrency winners, then remaining
alternatives by decode rank.

Retest on held-out math, JSON and prose at C1, C2 and C4, three cold
lengths and the three mixed scenarios below. A candidate must win one
phase across its cells, improve that phase in the screen, guard the
other phase and preserve mixed service. One mixed trace can veto a change
if a decoder's maximum gap or a request's time to first token grows by
more than 10% over the control median. It cannot establish a speedup.

A change to the idle prefill chunk cannot reduce the number of walks
for a prompt that fits in both chunks. If every actual prompt in a length
bucket fits both, keep that bucket as a regression check alone. Require
an improvement on at least one affected length and a win on every affected
length for a prefill recommendation.

A warm decoder also masks the idle chunk. Give chunk finalists a second
admission check with fresh controls. Start a 6,144-word document on an
idle server, then introduce two short requests 250 ms apart. Require the
first dispatch to overlap the document's native prefill. Compare median
time to first token over three trials per request against the midpoint of
the two control medians. Any increase over 10% vetoes that change.

For each target cell, the held-out median has to beat the faster control
median by more than the largest of 1%, twice the relative median absolute
deviation and the difference between the controls. At least two of the
three paired measurements must also beat both controls by this margin.
For the other phase allow at most 1% lower decode or 3% longer prefill.
The screen has the same regression limits relative to the midpoint of
its two controls. These thresholds guide selection. They do not estimate statistical
confidence. A failed gate calls for further measurements if the change
is worth pursuing.

The optional reference executable brackets the retest with the original
server. Compare both unchanged boots with the original separately from
policy gains. Each boot contributes its median in each cell. With two
boots the midpoint of the two medians represents that executable. A
proposed change must pass the 1%, 3% and 10% limits against the original
executable too. If the unchanged policy misses a limit, withhold the
recommendation and investigate the individual boot deltas and control
drift. Keeping the same settings alone cannot establish that a new build
is safe to deploy.

The server log supplies the build revision. Each boot checks rank process
identities, executable hashes, zero swap, operation streams and cold work.
Match the prompts and greedy outputs across boots, including mixed and
cold requests. NIC counters remain outside the score.

`candidate.json` contains the template with the shortlisted patch, or its
original settings if no alternative qualifies. `audit.json` records the
comparisons. Check a proposed deployment with the full uninstrumented
[serving campaign](../benchmarks.md#workload-and-timing) before publication.

## Collective profiling

Set `engine.profiling` in a copy of a deployment. The head distributes the
setting to all ranks before CUDA graph capture.

| Value | Effect |
|---|---|
| `off` (default) | Original flag kernel, no detailed trace. Existing explicit debug and `DGPP_BUS_TIMELINE*` settings still work. |
| `timing` | Emit the existing graph and stream summaries and sampled eager timings at INFO. No additional device stamps. |
| `detailed` | Also capture flag observations on a multi-rank deployment with `engine.collective_transport` set to `flag`. |

Use a fresh launcher log directory for each run. The detailed mode writes
`serve_rank<R>.flags.tsv` in each rank's working directory. The launcher
collects the peer files at shutdown. Detailed mode takes precedence over
the legacy generation dump. Use short runs because the trace grows with
every collective and writing it affects timing. Large bulk prefill transfers
do not use the latency path's flags.

```sh
python3 scripts/flag_profile.py "$LOG_DIR" --world 4
```

Each row identifies the collective generation, window, graph variant,
zero-based node within that window, operation, BF16 element count and
zero-based part. A stream operation has window 0 and variant and node -1.
The last columns record when block zero observed that peer's flag on that
local lane. A zero indicates an inactive lane or a clipped partition.
For partitioned transfers the flag is the generation on the last transmitted
chunk. Local observations can lag wire arrivals, particularly when the
previous part is still folding. Compare durations on each GPU clock. Never
subtract timestamps from different ranks.

The reader measures staging once per generation, then the interval to the
last observation and the remaining time until all blocks finish. Observations
before all blocks have staged contribute zero additional wait. The remaining
time can include barriers and payload checks. The spread compares the active
observations in each part. The ordinary timing mode's flag skew is a
completion proxy and cannot establish that all peers arrived simultaneously.

## Resident prefetch sweep

Build `ergo_forward_check` and prepare a comma-separated file of token IDs
from the target tokenizer. Use a representative prompt long enough to cover
the prefill work of interest. The launcher takes the model and site from
the deployment. Pass the execution options explicitly, including KV format,
expert placement and draft options when comparing a drafted workload. A
draft directory must be accessible at the same path on all ranks.

Match the deployed graph capacity even when testing fewer live requests.
The tuning path sizes the row budget from the slot count times the verify
block size, subject to the engine floor and model cap. For example, a
four-slot deployment with eight-row block drafting needs 32 decode rows.
Use `--max-concurrency 4` even for a one-request probe on that deployment.
The ordinary forward tool defaults to the largest requested concurrency.
Pass the deployment's `--context` (KV token capacity), `--max-tokens`
(workspace rows) and `--prefill-chunk-tokens` for a matching allocation.
For a block drafter, `--lookup-draft N` takes the strong-match length.

After each sample the harness checks the engine's replay counters. Every
step must use one already captured graph covering the live set. The reader
checks the provisioned slots, decode ceiling, replay width, count and total
executed rows on all ranks. The JSON records `max_concurrency`,
`decode_rows` and `graph_slots`. Logs from before this check lack replay
evidence. Rerun those measurements. A queued workload or a serving mode
that intentionally uses multiple graphs per step needs a separate test.

Run on an idle fabric with no serving world or concurrent build. Set `OUT`
to a fresh results directory and `IDS` to the prompt file. The example
uses plain decode and the four-Spark activation exchange.

```sh
export DGPP_BUILD_DIR="$PWD/build-release"
export DGPP_NO_SWAP=1
config=deploy/cluster_ergo_exl3-3.08bpw_w4.example.json
bash scripts/fabric_ergo_forward.sh --config "$config" "$OUT" 4 "$IDS" \
  --graph-steps 32 --requests 1,4,1,4,1,4 --kv-dtype fp8 \
  --collective-transport flag --ergo-activation-gather \
  --tune-prefetch medium/light,light/medium,medium/medium,off/light
```

The finite list contains up to 15 distinct `attention/ffn` pairs. The
harness adds the control before and after the list. The default is
`light/light`. Use `--prefetch-rate` and optionally `--ffn-prefetch-rate`
to select a different control. Each candidate uses the same resident weights,
KV allocation, bus and inputs. The harness warms every slot with the same four zero token IDs as the
server. It records graphs outside measured steps, closes each session and
retires the graph executables before reusing variant IDs. Ring and generation numbers keep advancing. The number of timed
decode steps is (candidates + 2) × request-count entries × graph steps.
All ranks follow the same schedule. A rank cannot stop early based on a
local timer.

| Deployment field | Work affected |
|---|---|
| `engine.l2_prefetch_boundary_rate` | Upcoming attention weights and, by default, feed-forward weights at layer boundaries |
| `engine.l2_prefetch_ffn_rate` | Optional override for the feed-forward boundary, currently implemented by the Ergo router and shared or dense up projection |
| `engine.l2_prefetch_layer_rate` | Read the output projection beside the fused projection and attention. Varies in the joint decode sweep. |
| `engine.l2_prefetch_boundary_window_mib` | Limit the bytes read beside a boundary. Varies in the joint decode sweep. |

The rates are `off`, `light`, `medium` and `full`. For ordinary loads on the
default layout these issue zero, two, four or eight vector loads per thread
on 16 blocks. The intermediate rate uses 256 KiB in flight. This sweep only
varies boundary intensities. Its fresh-session prefill measurement guards
against regressions. It does not search prefill kernel configurations.

The harness compares every request's tokens with those of the first trial. The
launcher runs `scripts/spark_tune.py` on all rank logs and writes
`prefetch.json`. The reader checks work, sample order and token digests before
using rank zero's times. It takes the median aggregate committed decode
tokens/s per concurrency, excluding prefill's first token. Prefill is the
median fresh-session time in seconds per request. The harness opens the
requests serially without a serving prefix cache.

## EXL3 expert kernels

The two isolated experiments below use
the same setup and plain decode as the prefetch example. Assign a fresh
output directory to each and set `LONG_IDS` to a token file long enough
for the intended prefill chunk.

### Slot kernels for decode

```sh
bash scripts/fabric_ergo_forward.sh --config "$config" "$OUT/slots" 4 "$IDS" \
  --graph-steps 32 --requests 1,4,1,4,1,4 --kv-dtype fp8 \
  --collective-transport flag --ergo-activation-gather \
  --tune-exl3-slots 3/8,8/3,3/3,4/4
```

Each pair caps the asynchronous copy pipeline for the up and down
projections respectively. The control is `8/8`. Caps 3, 4 and 8 are
compiled into the same binary. Each one determines the shared memory
layout, the unrolled startup and the immediate operand of
`cp.async.wait_group`. The host selects a specialization at graph capture.
Each bit width still obeys the shared memory budget. A cap of eight may
therefore produce fewer than eight stages.

Only runs of 1 to 16 rows use these variants. Larger runs keep the
existing kernel. A short prompt may also use the slot kernels, so the
prefill check matters. The first two candidates change one projection
at a time. The remaining two test interactions. Even if all eight
alternative pairs are requested, the harness records ten policies
including both controls.

### Grouped kernels for prefill

```sh
bash scripts/fabric_ergo_forward.sh --config "$config" "$OUT/groups" 4 "$LONG_IDS" \
  --graph-steps 32 --requests 1,1,1 --kv-dtype fp8 --prefill-chunk-tokens 2048 \
  --collective-transport flag --ergo-activation-gather \
  --tune-exl3-groups 0,96
```

The threshold selects a 128-row tile when an expert segment has at least
that many rows remaining. Shorter segments use 64-row tiles. Zero forces
64-row tiles. The control is 65 unless `--moe-wide-min-rows` sets another
value. The adapter requires activation exchange and more than 64 prompt
rows in a chunk. Use prompts that give experts enough rows to hit the
thresholds being compared. This sweep holds the slot kernels fixed.

The launcher produces `exl3-slots.json` or `exl3-groups.json`. Pass
`--mode exl3-slots` or `--mode exl3-groups` to `scripts/spark_tune.py`
to rescore the logs. To validate a finalist in a separate serving world, use the following
optional deployment settings. The head validates the values and distributes
them before allocating the model and capturing any graphs.

| Setting | Default | Allowed values |
|---|---:|---|
| `engine.exl3_moe_up_stages` | 8 | 3, 4, 8 |
| `engine.exl3_moe_down_stages` | 8 | 3, 4, 8 |
| `engine.exl3_moe_wide_min_rows` | 65 | 0 through 128. A nondefault threshold requires activation exchange. |

The stage caps select a compiled specialization on the host. The ordinary
deployment keeps its previous specialization and journal format.

## Discovery without a preferred policy

Add `--discovery-rounds N` to run every listed policy once per round,
without inserting a control. Use 3 to 16 rounds and 2 to 16 distinct
policies. Pass `grid` in place of an explicit list to use these sets.

| Argument | Policies per round | Values |
|---|---:|---|
| `--tune-prefetch grid` | 16 | All pairs of off, light, medium and full for the two boundaries |
| `--tune-exl3-slots grid` | 9 | All pairs of 3, 4 and 8 stages |
| `--tune-decode grid` | 16 | Joint sample of three rates, the boundary budget and both stage caps |
| `--tune-exl3-groups grid` | 9 | 0, 1, 32, 48, 64, 65, 80, 96 and 128 rows |

For example, use a fresh directory for each of the following runs.
These commands use plain decode. Include the same draft flags throughout
when testing a speculative deployment.

```sh
for mode in prefetch exl3-slots decode; do
  bash scripts/fabric_ergo_forward.sh --config "$config" "$OUT/$mode" 4 "$IDS" \
    --graph-steps 16 --requests 1,4 --kv-dtype fp8 --ergo-activation-gather \
    --collective-transport flag --discovery-rounds 3 "--tune-$mode" grid
done
bash scripts/fabric_ergo_forward.sh --config "$config" "$OUT/exl3-groups" 4 "$LONG_IDS" \
  --graph-steps 16 --requests 1 --kv-dtype fp8 --prefill-chunk-tokens 2048 \
  --ergo-activation-gather --collective-transport flag --discovery-rounds 3 --tune-exl3-groups grid
```

A joint policy is `attention/ffn/layer/boundary_MiB/up/down`. For example,
`light/light/medium/12/4/8` varies the in-layer rate, budget and up cap
from the default `light/light/light/20/8/8`. The joint grid uses 4, 8,
12 and 20 MiB. It samples 16 of the 2,304 combinations using an orthogonal
array with five columns. The last column selects one of four stage pairs.
Together with the slot grid it exercises every pair of levels for any
two of the six settings. It cannot isolate each interaction, prove an
optimum or guarantee that a capped kernel or budget changes the work
for every tensor shape. The isolated boundary and slot sweeps give a
comparison with all other settings held steady.

With three rounds the four grids cost 150 visits across four
model loads. Budget each visit for graph recording, fresh prefill and
the requested decode steps at each concurrency. The start position
rotates and the schedule alternates forward and backward offsets. With
as many rounds as policies, every policy occupies every position once.
Shorter runs use distinct positions for each policy.

The reader verifies the schedule and ranks policies without a reference.
For each concurrency it takes the median within each visit, then the
median across visits. It measures percentage loss to the best result at
that concurrency, using decode tokens/s for the first three grids and
prefill seconds per request for grouped kernels. The smallest worst loss
leads. The JSON keeps all exact ties, the leaders at each concurrency and
all remaining policies. A policy is competitive when it is within the
larger of the minimum margin and the two variation estimates at every
concurrency. A noisy policy can merit a retest without meriting deployment.
The reader repeats the ranking with each round omitted in turn. A unique
leader that survives every omission gets `stable_lead: true`. This checks
sensitivity to a single round. It provides no guarantee against persistent
jitter or prompt bias.

Discovery has no shortlist. Compare strong alternatives with the deployed
settings on independent prompts by omitting `--discovery-rounds` and
listing the alternatives explicitly. For example, an isolated stage
challenger can be checked alongside a joint finalist in one run.

```sh
bash scripts/fabric_ergo_forward.sh --config "$config" "$OUT/confirm" 4 "$HELD_OUT_IDS" \
  --graph-steps 32 --requests 1,2,4,1,2,4,1,2,4 --kv-dtype fp8 \
  --collective-transport flag --ergo-activation-gather \
  --tune-decode light/light/light/20/4/8,light/light/medium/12/4/8
```

Run grouped finalists on an independent long prompt. Record separately
whether discovery placed the serving policy first and whether a challenger
subsequently improved on it. A failed challenge alone cannot establish
that discovery recovered the serving policy.

```sh
python3 scripts/spark_tune.py "$OUT/decode" --mode decode --world 4 \
  --confirm-with "$OUT/confirm" --json-out "$OUT/decode-audit.json"
```

This audit requires the same source revision, executable digest, model
and fixed launch options, a different prompt digest and at least three
repetitions per concurrency in the confirmation. Use the same order for
fixed flags. The confirmation may include additional concurrencies. For
`prefetch` and `exl3-slots`, a joint confirmation only counts as a test of
an isolated leader if all other settings match the control.

The audit reports `control_led` only for an outright first place in
discovery. It distinguishes `control_absent`, `tied`, `untested`,
`challenger_failed` and `challenger_passed`. Check `stable_lead` separately.
An eligible challenger has cleared a resident screen. Use a further
independent serving test before changing any deployment.

## How the sweep handles jitter

The launcher records the revision, executable and prompt hashes and run
options. It snapshots NIC counters before launching the ranks and after
they exit. Inspect `roce-delta.txt` for changes across the **whole sweep**.
Missing snapshots produce a warning. Sequence errors, retransmissions and
discards can help explain a noisy run. They cannot identify a responsible
switch or attribute events to a specific policy. The reader uses only
validated work and end-to-end step and prefill times for selection. Neither
the NIC counters nor the flag observations enter the score.

For confirmation at each concurrency the reader requires at least three repetitions and
checks both the medians and a strict majority of matching repetitions.
For example, it compares the second C4 sample with the second C4 sample
from each control. Prefetch, slot and joint decode sweeps use the following checks.

* Decode must beat the faster control by more than the largest of 1%,
  the relative difference between the control medians and twice the
  relative median absolute deviation of any of the three sets of decode
  rates. The variation estimates use the repetitions at this concurrency.
* Prefill must stay within 3% of the faster prefill control or improve.

The grouped sweep targets the percentage reduction in prefill seconds
against the faster control. It calculates the same noise threshold from
prefill times and limits decode regression to 1% at each concurrency
(`--decode-limit-pct`).

These are screening heuristics. Adjust the minimum gain and prefill limit
with `--min-gain-pct` and `--prefill-limit-pct` when rerunning the reader.
The JSON includes the measured variation, required margin and paired wins.
The shortlist maximizes the smallest gain in the target phase across
concurrencies, breaking ties on the worst change in the other phase.
A null shortlist retains the control. The process never changes a deployment.

Persistent congestion can affect several consecutive samples. Rerun just
the finalist between fresh controls on an independent pass to limit the
cost of confirmation. Keep the control if the improvement disappears.
Verify a repeatable candidate with profiling off, held-out prompts, longer
contexts and the [serving campaign](../benchmarks.md#workload-and-timing).
Use that campaign for published throughput, cold prefill and quality.

## Checking queued decode

The serving campaign submits C8 as a concurrent burst. On four slots,
the admission order determines which requests wait for a slot, which
sequences decode together and how many decode steps finish the workload.
A change in that order can move a class median.

Use `scripts/spark_queue.py` for a diagnostic comparison when a queued
result changes. On an idle reserved cluster, pass the same deployment and
two executables. The default prints a plan. Add `--run` for measurements,
then `--review` for an offline audit.

```sh
python3 scripts/spark_queue.py --config deploy/cluster_ergo_exl3-3.08bpw_w4.example.json \
  --bin "$CANDIDATE_BINARY" --reference-bin "$ORIGINAL_BINARY" \
  --classes math prose --out "$QUEUE_OUT"
```

The client takes the C8 prompts used by the campaign, waits for the
server to see each submission before sending the next, and verifies four
active and four queued requests. The four rotations put each prompt in
the leading group twice. Run the original, candidate, candidate and
original executables in that order. The report compares the mean of
each pair of engine decode rates within an order and gives the median
change across orders. Check the transcript match, decode steps, executed
rows and individual changes before interpreting the result. Even ordered
admission leaves room for different scheduling decisions. The ordinary
campaign remains the source of published C8 rates.

## Concurrency and mixed traffic

`--requests 1,4,1,4,1,4` tests one and four live decoders three times
each. Each group finishes its prompts before taking any decode steps.
The resident shortlist therefore cannot predict the effect of admitting
a long prompt while requests are generating. The serving campaign also
runs its cold prefill probes separately from its concurrency sweep.

For a shortlisted policy, use the [admission benchmark](../continuous-batching.md)
on reserved baseline and candidate servers in alternating order with the
same request schedule. For example, on a four-slot deployment, start one
decoder, introduce a cold document and send up to two more requests while
the document is being processed.

```sh
python3 scripts/serve_admission_bench.py --url "$URL" --label "$LABEL" \
  --out "$OUT/mixed.json" --trials 3 --metrics-interval 0.1 \
  --scenarios solo_decode solo_prefill mixed_short mixed_long sustained_busy \
  --prompt-words 2048 --decode-tokens 384 --arrival-tokens 64 --arrivals 2 --interval 0.25
```

The benchmark checks that the same native prefill is active on both
sides of the first arrival. For mixed runs, verify a positive change in
`scheduler.mixed_steps`, zero cached prompt tokens and the intended live
request count. Compare arrival time to first token, time to finish the
long prompt and the existing stream's update gaps. Stream updates can
contain several tokens. The scenario wall rate includes admission and
prefill. These measurements stay separate from the resident score.
For a direct progress check, `scripts/prefill_fairness_check.py` supports
one or two existing streams during a long prefill.
