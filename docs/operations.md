# Operating DGPP

DGPP runs one `dgpp-serve` process per node. Rank 0 serves HTTP and
coordinates requests through the admission journal; peers follow the same
scheduler operations. The examples below use GLM-5.3 on four Sparks.
Other model templates use the same launcher with their own memory and
engine settings. See the [tuning guide](optimizing_performance.md) for
tradeoffs and the [configuration reference](configuration.md) for defaults
and supported values.

The [Ling 3.3 Flash DSpark template](../deploy/cluster_ling-3.3-flash_nvfp4_w4_dspark.example.json)
requires four ranks. Each rank needs the entire target snapshot, including
the vision processor settings, and the separate BF16 drafter. The first
load creates about 81 GiB of target weights and 3.2 GiB of draft weights
per rank in the resident cache. On shared storage, allow extra time for
all four ranks to read their slices and use a local resident cache.
The memory plan of 113.11 GiB per rank before driver overhead includes
5.72 GiB for lossless decode copies with `engine.bf16_weights=bf12+bf16`.
Setting it to `checkpoint` saves that memory and uses the same resident files.
See the [model card](model_cards/Ling-3.3-flash.md) for setup and chat.

The [Muse Glimmer templates](model_cards/Muse-Glimmer-1.5-30B-NVFP4.md)
use BF16 KV and the NVFP4 assistant checkpoint on every rank. Use native
activations for Meta NVFP4. The [NVFP4A16 Hybrid](model_cards/Muse-Glimmer-1.5-30B-NVFP4.md#nvfp4a16-hybrid)
templates select BF16 activations and lossless BF12 vocabulary storage.
The two-bit screen selects proposals for target verification.
Use `reasoning_effort` on chat requests. The template rejects
`enable_thinking`.

The [NemoChonk Flash templates](model_cards/NemoChonk-Flash-422B-A24B-Preview.md)
use Mistral's consolidated shards and Tekken tokenizer. Allow 87 GiB per
rank on three Sparks or 66 GiB per rank on four for local resident images.
The [NemoChonk Nano templates](model_cards/NemoChonk-Nano-95B-A7B-Preview.md)
use the same file format. Allow 58, 32 or 19 GiB per rank for resident
images on one, two or four nodes, respectively. Each world size uses a
separate cache entry. Keep `engine.activations` at `native` and
`engine.kv_dtype` at `fp8` for both models.

For LoRA adapter loading or access to logits and activations, see
[runtime adapters and research inference](runtime-adapters.md). Adapter serving
uses `engine.runtime_adapters=true` and `engine.runtime_adapter_path`; the
launcher stages the bundle on every node, and each server validates it against
the base checkpoint. Changing the adapter requires restarting the serving world.
Startup verifies metadata and factor hashes without scanning base weight contents.
Set `engine.runtime_adapter_verify_weights=true` for full base-weight hashing on
every rank, with per-shard progress logs; this can add minutes to startup.
The shipped Mixed346 template retains its graphs, MTP, prefix caching and
memory formats with the adapter flag and path added. The guide lists other
supported settings and compatibility bounds.

Inspection and tensor capture use a separate worker with
`engine.research_tools=true`. Inspection reads metadata only; the worker
loads the checkpoint on demand across one, two or four nodes. Its launcher
owns separate process records and research ports. Reserve the participating
nodes for the worker and stop it before starting a serving deployment there.

## Sampling penalty defaults

Set [sampling penalties](configuration.md#sampling-penalties) in the
local deployment JSON. For example, merge this fragment into the
deployment, keeping the other fields in `engine`.

```json
{
  "engine": {
    "repetition_penalty": 1.1,
    "frequency_penalty": 0.2,
    "presence_penalty": 0
  }
}
```

The [model endpoint](optimizing_performance.md#applying-and-comparing-changes)
reports the effective defaults. Every rank receives the resolved request
parameters, including for greedy requests without logprobs.

The full host sampler, eager greedy reports and bus sampling fold skip
context counting and penalty application when the effective repetition
penalty is 1 and both additive penalties are positive zero.
Active penalties and negative-zero values retain their
arithmetic. This needs no separate enable flag. The sampling contract uses
non-NaN logits, round-to-nearest and gradual underflow; floating-point
exception flags and traps are not preserved by neutral preparation elision.
Bias, masks, selection, probability reporting and RNG handling still run.

The synthetic host microbenchmark compares automatic preparation with the
original count-and-apply reference in one executable, for both neutral and
active parameters. It also measures the full stochastic host sampler:

```sh
cmake --preset ci
cmake --build build-ci --target host_penalties_bench -j 4
build-ci/host_penalties_bench
```

These host timings are not decode throughput. Use the serving procedure in
[the benchmark guide](benchmarks.md#reproduce) for model-level measurements.

## Transcript comparison diagnostics

`scripts/serve_load.py` and `scripts/timed_load.py` accept
`--isolation C --json-out RUN.json` with C from 2 through 16 to compare
prompt 0 alone with the same prompt alongside C-1 companions. Values 0
and 1 skip the comparison. A text or completion-token-count mismatch
still exits unsuccessfully. The JSON report is saved before that exit,
with an `isolation` object containing the complete solo and batched response
records, separate text and token-count match flags, and the first differing
Unicode code-point index (null when the texts match). The timed client also
saves the comparison before its final scheduler-counter check. If that
check fails, the client records `isolation.counter_reconciliation_error`
and exits unsuccessfully even when the transcripts match. Isolation requests
are separate from measured `phases`, which remain empty on either failure.

Isolation response records include the effective JSON `request` body,
including any retry without the thinking toggle. Measured phase records
retain the prompt hash. Isolation requests use temperature zero
even when `--temperature` selects sampled throughput phases, and both
clients reject non-finite temperatures. The top-level thinking fields
describe measured phase requests, or the requested mode if none ran.
Read the isolation response records for any isolation-only fallback.
Successful comparisons remain in the report as later phases are saved. This preserves
evidence for investigating a mismatch without establishing its numerical
cause or changing the exact comparison requirement.

## Hy4.1-flash

Use the [deployment table](model_cards/Hy4.1-flash.md) to select Tencent BF16
or RadixArk NVFP4. For RadixArk check the startup log for `experts NVFP4`
and the expected Engram placement. On one node, check that the four
mapped table paths point to local storage.
For FP8 KV, confirm that every rank reports `kvdt=fp8` and
`pfattn=fp8 dcattn=fp8`. Hy4.1 selects native attention from
the cache format for the target and DFly.
On each rank, check the Hy4.1 residency line for the packed matrix
count and actual resident bytes. Expect a separate cold load when
changing between BF12 and the original checkpoint. The image key
includes the partition and weight form. Keep the rank images local
even with a shared Hugging Face cache. With DFly enabled, check that
every rank restored or built the draft groups and reports verification
depths `[0,1,2,3]` by request. See the [model card](model_cards/Hy4.1-flash.md)
for memory sizing, startup and request examples.

## MiMo native MTP and prefill options

MiMo defaults to upstream's recursive block-0 drafting. To use all three
checkpoint heads, set `DGPP_MIMO_NATIVE_MTP=1` on every rank and set
`engine.mtp: true`, `engine.mtp_depth: 3` in the deployment JSON. The loader
requires three checkpoint heads when native drafting is enabled; a model
without MTP remains valid. For example, using the normal site configuration:

```sh
DGPP_MIMO_NATIVE_MTP=1 DGPP_RESIDENT_CACHE=off \
  python3 scripts/dgpp-cluster up --config /path/to/mimo.json
```

The launcher forwards these `DGPP_` settings to peers. Verify the resolved
configuration and both rank startup logs. Restart all ranks to change them.
Unset `DGPP_MIMO_NATIVE_MTP` and set depth 1 to return to the default control.
`DGPP_RESIDENT_CACHE=off` disables resident image caching; `0` does not.
Loading extra heads changes the resident image layout and memory requirement.

Native MTP loads blocks 0/1/2 and keeps their independent paged K/V state,
plus backbone history and rollback buffers. Prefix snapshots include that
history, so the same prefix-cache byte budget retains fewer snapshots. The
2048-row native walk limit is an internal chunk size, not the context limit.
`engine.kv_capacity` is a shared pool across active requests. Our measured
C2 configuration used 131072 tokens total, BF16 K/V and a 1.5 GiB prefix
budget; it does not provide 128K simultaneously to each request.

Two independent, default-off prefill switches are available:
`DGPP_MIMO_PREFILL_LAST_HEAD=1` projects only the requested final prefill
rows to vocabulary logits, and `DGPP_MIMO_MTP_CACHE_ONLY=1` avoids unused
attention/MLP work during one-head history updates. Native MTP already uses
cache-only updates for history and unselected heads. All flags must agree
across ranks. The final-row projection changes GEMM shape; validation uses
numerical tolerances and top-1 checks rather than a universal bitwise claim.

Native MTP3 improves acceptance on the measured code, JSON and arithmetic
probes, but slows the prose probe relative to MTP1. Use the
[reproduction procedure](experiments/mimo-benchmarking.md) to compare
representative traffic. The [native MTP experiment](experiments/mimo-native-mtp.md)
and [prefill experiment](experiments/mimo-upstream-ports.md) describe the
configurations and limitations.

## Dory1.0-4B loop options

Dory serves the exact path by default: the checkpoint's own
`n_recurrent_loops` (2) and the `per_loop` K/V policy, where every loop of
the recurrent block keeps its own paged K/V planes. Both are
[engine keys](configuration.md), not environment variables:
`engine.dory_loops` overrides the loop count and `engine.dory_kv_cache:
"last_loop"` shares one plane per attention layer and keeps only the last
loop's rows, roughly halving the recurrent block's pool at a lossy cost —
one cold prefill is bitwise the same under either policy, but decode rows
and prefix reuse of a mid-loop state differ from the exact walk. The
family is one rank and has no draft layer: `--world > 1`, `engine.mtp`,
the drafter keys and the other families' loop keys are refused at startup,
not ignored. The pool is BF16 only (`engine.kv_dtype` other than `bf16`
says so and stays BF16). See the
[model card](model_cards/Dory1.0-4B-NVFP4.md) and the
[architecture plan](dory_plan.md).

## Qwen sparse prefill attention

Qwen QSA uses the tensor-core warp kernel for prefills of at least 128 rows
with supported head groups. To use the previous partial kernels for all
prefills, launch with `DGPP_QSA_WARP=0`. The cluster launcher forwards this
setting to every rank. Restart the deployment to change it. The flag
controls the attention partials only. The sparse indexer chooses its
scoring and selection kernels automatically. Decode and shorter prefills
retain their existing kernels in both modes.

## Configure and start

For a new machine, follow [Getting started](getting-started.md),
including dependency installation. HTTP defaults to all IPv4 interfaces
(`0.0.0.0`); setup's bind-address prompt or `--http-bind` sets the site default. Deployment
`http.bind_host` and `http.port` override `.env` defaults. The service has no
TLS or authentication; see [networking](networking.md) before exposing it.

Add the settings from [`.env.example`](../.env.example) to the repository's
`.env`, preserving any credentials already there. Set `DGPP_NODES` to the
space-separated node addresses in rank order and `DGPP_SSH_USER` to the
SSH login. Ports and common log, staging and release paths also live there.
Scripts read this file automatically; exported settings take precedence.
Use `DGPP_ENV_FILE` for a different site file.

Copy a model template from `deploy/` to a local deployment JSON, or pass an
example directly with `--config`. The JSON selects the model, `world_size`
and engine settings. A world takes the first `world_size` nodes from `.env`;
switching models does not require copying addresses between JSONs. Any rank
count the node list can staff is accepted. Whether a model runs at that count
is decided where the answer is known: the engine refuses a geometry that does
not divide by the world, and each rank refuses a memory plan that does not fit
its node.

The [deployment catalogue](../deploy/README.md) lists the templates and
their launch overrides. Each model card covers checkpoint preparation,
including the [DeepSeek 1214 Engram files](model_cards/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw.md#prepare-the-checkpoint).
See [applying and comparing changes](optimizing_performance.md#applying-and-comparing-changes)
for a one-launch override or a change to your local JSON.

Check the [memory plan](#memory-on-a-serving-node) after changing weight
storage or KV capacity. For models that release the original BF16 matrices
after packing, the startup log reports the bytes returned and the plan
includes scratch space for expanding those weights during prefill. See
[weight storage and placement](configuration.md#weight-storage-and-placement)
for the formats supported by each model.

Serving allocates FP32 vocabulary logits for the decode/verify capacity,
with a floor of eight rows, across Qwen, GLM-4.7, GLM-5.3, GLM-5.3-Flash,
DeepSeek-V4.1 and MiMo. Prefill projects the final row of each request into
that buffer. Hidden states retain their original layout for cache snapshots
and MTP. For a vocabulary shard of `V` entries, a prefill capacity `T` and
decode capacity `D`, this saves `(T - D) * V * 4` device bytes per rank.

Qwen3.8-27B-FP8 (`qwen3_5`) serves its native block-FP8 projections exactly by
default: decode rows through the block-scaled FP8 GEMV / streaming MMA, prefill
through the dequantized bf16 GEMM, the BF16 lm head as shipped. Two opt-in
levers trade exactness for speed and must be named in the config:
`engine.dense_weights: "fp8"` requantizes the lm head to block FP8 (half its
bytes per decode row, 15 ms of a 3-row MTP pass; the templates ship it, the
eval holds at 39/40 on HumanEval and GSM8K and the acceptance is unchanged), and
`engine.prefill_fp8_per_tensor: true` runs the prefill GEMMs on cuBLASLt's
per-tensor e4m3 kernels (about 2x the prefill rate, +23 GiB resident). Both
change greedy transcripts (the head within the first tokens, the prefill
recipe at long context), so a deployment that enables them is not the
checkpoint's model. `engine.prefill_activations: "native"` is different in
kind: it runs the checkpoint's own activation recipe on prefill rows (for the
NVFP4 release, NVFP4 MLP inputs with its shipped input globals on the fp4
tensor cores and per-token e4m3 inputs for its channel-FP8 projections on the
e4m3 tensor cores; for the FP8 release the blockwise product), so it is the
published model's numerics rather than the bf16 upcast of them. The dense family supports worlds 1, 2 and 4.

The current dense templates use the DFlash2 drafter (`engine.dflash_model`)
with `mtp` off, `decode_graph` on and adaptive verification depth at worlds
1, 2 and 4. The earlier eager world-1 configuration with `decode_graph` off
remains available; its own options are
`engine.dflash_verify_graph` (the multi-slot verify as a captured graph, the
default), `engine.dflash_draft_batch` (stacked redrafts, the default) and
`engine.dflash_depth` (a verify-depth cap, 0 = the block). None of them
changes a transcript: the drafter only proposes, the greedy verify decides.

The [Qwen3.8-27B NVFP4 checkpoint](model_cards/Qwen3.8-27B-NVFP4.md) uses
the same dense architecture and DFlash2 templates. Its mixed native FP4,
channelwise FP8 and BF16 weights are loaded without requantization;
`dense_weights: fp8` and `prefill_fp8_per_tensor` are rejected for this
checkpoint; `prefill_activations: "native"` is its own recipe (NVFP4 MLP
activations with the shipped input globals). The model card links the matched performance and quality
measurements, including the remaining four-node C1 prose decode exception.

Qwen FP8 and packed heads keep the full product's kernel selection and
accumulation order. BF16 heads use the existing small-row projection, which
can change FP32 rounding. Acceptance uses an FP64 oracle and teacher-forced
quality checks; cache, draft, and fixed-token decode checks remain strict.
GLM-5.3-Flash already selected prefill tails, so its change is storage only.
Diagnostic constructors keep full storage by default. For an A/B fallback,
set `DGPP_PREFILL_HEAD_ALL_ROWS=1` in every rank before memory planning and
startup; Flash retains its existing selected-row projection.
See [numerical validation](numerics.md) for the serving-head probe.

Qwen NVFP4 expert prefills run W4A16 by default. `DGPP_MOE_W4A4=1` in every
rank process opts into the W4A4 path (the checkpoint's calibrated activation
scale when it carries one, a dynamic per-row scale otherwise). That is a
lossy activation step. PR #50 reported a BFCL comparison; the paired
teacher-forced and task-evaluation gate in issue #68 remains outstanding.
Treat the opt-in as an experimental accuracy tradeoff. Calibration scales
alone never enable it. `DGPP_MOE_W4A4_MIN_ROWS`
defaults to 256 routed rows. Hidden and local expert widths must be multiples
of 64 and at most 16384; other shapes and decode use W4A16. Memory plans
include the activation workspace only when opted in (28.2 MiB per rank for
standard Qwen chunks).

The [single-node guide](qwen38_single_spark.md) covers memory planning and
resident-versus-mapped placement.

```bash
scripts/dgpp-cluster up --config deploy/cluster_glm-5.3-flash_nvfp4-fp8_w4.json
scripts/dgpp-cluster status --config deploy/cluster_glm-5.3-flash_nvfp4-fp8_w4.json
scripts/dgpp-cluster down --config deploy/cluster_glm-5.3-flash_nvfp4-fp8_w4.json
```

`doctor` performs read-only preflight checks locally and over SSH; `up` runs
it automatically. Use `doctor --local-only` to inspect just rank 0.
`--skip-preflight` is available for diagnosis, but does not bypass process
ownership checks. `up` refuses a running deployment unless `--replace` is
explicitly requested. Stop jobs from older launchers with their original
launcher before upgrading: an unrecorded process is never adopted or killed.

`down` and `status` without `--config` (or with `--all`) check every
deployment recorded under `DGPP_LOG_DIR/deployments`, whatever deployment
file each was started from. `status` lists running deployments and any whose
state cannot be checked, with their ranks and the end of rank 0's log. When
all are confirmed stopped, it prints `no deployments running`. `status --all`
also lists stopped deployments as one line each with when and how rank 0's
log ended. `down` stops the ones that are running and names each one by model,
world, namespace and deployment file. Use this to stop whatever is holding
the ports before starting another deployment. `up` always starts one deployment:
without `--config` it uses `DGPP_CLUSTER_CONFIG` or the default deployment file.

Pass the same `--config FILE` to `up` and to a `down` or `status` aimed
at one deployment. `scripts/dgpp-cluster resolve --config FILE` prints the merged
runtime configuration without launching or contacting any node. At startup,
the launcher saves it as `<log_dir>/cluster.resolved.json` and stages the same
content to peers as `<stage_dir>/cluster.json`. Neither `.env` nor its tokens
are copied to peers. Direct `dgpp-serve --config` commands need this resolved
JSON, not the deployment template.

The launcher defaults to `build-release/dgpp-serve` when no installed release
or `DGPP_BUILD_DIR` override is selected. `--bin PATH` selects another binary;
use `--bin build-ci/dgpp-serve` to deploy a testing build with debug symbols.
`--log-dir DIR` overrides the log directory,
and `--knobs "FLAGS"` appends server flags after the file settings.
The compatibility wrapper `scripts/serve_run.sh` maps
`DGPP_SERVE_KNOBS` and `DGPP_SERVE_LOG` to those options.

For builds made on x86 Linux, follow [cross-compiling](cross-compiling.md)
to stage the ARM64 server and its CUDA libraries before transferring them to
the Spark. Cross-compilation does not launch or update a deployment.

Rank 0 reads the shared engine settings, applies flag overrides and sends
the result to peers before model construction. Peers use their files for
bootstrap addresses and local paths; they log differences from the
settings received from rank 0. Every rank then checks the effective
configuration digest. The journal's settings record also rejects mixed
binary versions.

After model and engine construction, each peer reports readiness over the
journal connection. Rank 0 waits for all peers before releasing graph warm-up
or eager serving. This wait uses `engine.rendezvous_timeout_ms`. When rank 0
uses the local n-gram cache, it allows at least an hour for this step in
case another rank still needs to stage its tables. A missing peer fails
startup with its rank in the error. Slow checkpoint loading therefore
does not consume the first collective's execution timeout. Collective watchdogs
retain their normal limits once execution begins.

For development runs, `up` stages the binary and config to peers. For an
installed release, it stages the config and runs each node's installed
binary. It starts rank 0, waits for its rendezvous listener, starts peers
through SSH and waits for `serve: listening`. That log line indicates
HTTP readiness. Warm GLM-FP8 resident images took 15–25 s to reach it in
the recorded deployment; the first checkpoint load took about 4.5 minutes.
While waiting, the launcher prints rank 0's log path and reports elapsed
time, process liveness and the latest log line every ten seconds. It checks
the head process every two seconds; an exit reports its status and ten
untruncated trailing log lines, then triggers peer cleanup. A living process
that does not become ready still reaches the journal or HTTP timeout.

The HTTP wait is 600 s, or 1,200 s with
`engine.runtime_adapter_verify_weights`. A first boot builds every rank's
weight image from the checkpoint and can need longer than that. When rank 0's
log shows an image with layers missing or use of the n-gram cache, the
launcher says so and waits up to an hour. Use `up --ready-timeout SECONDS`
to override the HTTP wait, for example when only a peer has a weight
image to build. A boot that is stopped keeps
the layers it wrote, and the next one builds the rest.

Use a separate config for each checkpoint. The [shared pool and admission
policy](optimizing_performance.md#context-and-admission) apply across all
request slots. The cost of a slot can change with context capacity.

**GLM-5.3-Flash NVFP4/FP8 on two nodes.** In this comparison each rank
held 94.71 GiB of weights on two nodes and 50.74 GiB on four. The two-node
run left about 12 GiB for context after reserving 3 GiB of headroom.
At four request slots with MTP the draft block's
hidden cache is what binds, so `cluster_glm-5.3-flash_nvfp4-fp8_w2.json`
takes the latent cache to FP8 and settles at 163,840 tokens: 106.57 GiB
planned against the 115.1 to 115.6 GiB these nodes report at boot. The boot's
ceiling tracks that reading — 177,024 tokens at 115.06 GiB free, 190,976 at
115.57 — so the shipped capacity keeps about half a GiB of slack under the
worst of it rather than chasing the best. A node that really had 117 GiB free
would hold 212,992 at four slots and 327,680 at two, but no node here does, so
no template carries those numbers. Re-size from a `--memory-plan` run on the
node that will be rank 0, remembering that the boot reads about 0.6 GiB less
than that check does. The draft block's hidden cache is 8 KiB per token
per slot, so slots are the context lever: the two-slot shape (`--knobs
"--max-concurrency 2 --kv-capacity 262144 --prefix-cache-gib 2"` on the
two-node template) holds 262,144 tokens with a 2 GiB prefix arena, and one
slot would reach about 534,000. Decode costs what the doubled per-rank weight read
implies, near 1.75x the four-node pace; prefill costs about 1.45x
(benchmarks.md §3 to §6).

### Prompt tokenization

Long letter and CJK runs automatically use bounded merge scanning; no setting
is needed. To reuse token IDs for recurring short pieces of prompts, add
`"tokenizer": {"word_cache_entries": 10000}` at the top level of the deployment
JSON. The default is `0` (disabled); the accepted range is 0–10000 whole slots.
Restart the deployment to change it. Rank 0 logs the configured capacity.

The cache retains mapped word strings and token IDs in host memory for the
loaded tokenizer. It shares results across requests, replaces colliding
entries, and bypasses busy cache locks. It does not retain whole prompts or
model state. Measure both repeated and novel inputs: cache misses add work,
and faster tokenization does not imply faster model generation. See
[tokenization](tokenization.md) for bounds and validation.

### Request preparation

Chat and legacy completion preparation runs in a persistent pool sized to the
configured engine concurrency. A slow preparation leaves HTTP free to serve
health checks and active streams. Ready requests reach admission in completion
order, so a later small request can proceed while an earlier large request is
still preparing. All workers being busy still causes queueing.

`dgpp_preparation_workers`, `dgpp_preparation_pending` and
`dgpp_preparation_payload_bytes` report capacity and occupancy.
`dgpp_preparation_queue_time_seconds` and `dgpp_preparation_work_seconds` report
wait and execution time per preparation stage. TTFT, request queue and end-to-end
latency now include preparation; response `timings` still describe engine work.
An exhausted request-count or retained-payload budget returns 503
`preparation_busy`; retry with backoff. Idle workers sleep, but concurrent text
or image preparation can compete with inference for CPU and memory bandwidth.

### Streaming keep-alives

Output delivery defaults to `http.stream_flush: "pass"`: a quiet HTTP loop
checks for queued output every 25 ms. Set `http.stream_flush: "wake"` in the
cluster JSON, or pass `--stream-flush wake`, to wake the loop when tokens,
logprobs, completion/error responses or file preprocessing results are ready.
The CLI overrides JSON; this is a rank-0 server setting, not a request option.
Only `pass` and `wake` are accepted. Preparation and file results always wake
HTTP, including in `pass` mode.

Wake mode reduces delivery delay and batching at the client. It can increase
HTTP CPU work and socket sends, especially with many concurrent streams;
measure client-side TTFT and update gaps alongside engine throughput and CPU
usage before enabling it for a deployment. Engine latency metrics do not
include HTTP delivery. A token, an SSE event and a client socket read are not
interchangeable counts. The default stays at 25 ms; maintenance polling and
keep-alive comments continue in wake mode. See [the flush comparison
procedure](http-stream-flush.md) for repeatable checks.

Streaming chat and text completions send the SSE comment `: keep-alive` followed
by a blank line after 30 seconds without output. This covers the admission
queue, prefill and pauses between output chunks. To change the interval, add
this top-level section to the deployment JSON:

```json
{
  "http": {
    "sse_ping_interval": 15
  }
}
```

The value is an integer number of seconds in 1–2147483647; `-1` disables pings.
Zero, fractional values, booleans and null are rejected. The binary flag
`--sse-ping-interval 15` overrides JSON and is also accepted through the
launcher's `--knobs`. Restart the server to change its default; the rank 0
startup log reports the effective interval. A streaming request can override
it with the top-level `sse_ping_interval` field, including `-1` to disable.
Precedence is request, CLI, cluster JSON, then the 30-second default.

Choose an interval shorter than the proxy or client's network idle timeout.
Keep response buffering disabled along the path; the supplied nginx example
uses `proxy_buffering off`. SSE parsers ignore comments, so they do not become
content, usage or finish events. They can keep a transport read alive even
when the application only receives parsed completion chunks, but do not reset
an application's deadline waiting for such a chunk. Server engine and shutdown
deadlines are unchanged. Non-streaming responses receive no pings.

### Large document and agent requests

Each `Content-Length` field must contain one unsigned decimal integer, with
optional surrounding spaces or tabs. Equal repeated fields are accepted and
normalized; conflicting values, comma-separated lists and malformed or
unrepresentable numbers receive HTTP 400 and close the connection. A valid length
above `http.max_body_bytes` receives HTTP 413. Exceptions escaping
`HttpHandler::handle` return a generic HTTP 500 JSON message; the server log retains
the diagnostic. Errors handled within the generation service are unchanged.
When rejecting a request, the parser stops accepting further requests and drains
queued replies before closing. Earlier pipelined replies remain intact even when
the client reads slowly or a later handler throws an exception.

The [request body limit](configuration.md#deployment-and-endpoint)
applies to the serialized JSON, including tool schemas, conversation
history and escaping. Rank 0 logs the effective `http.max_body_bytes` at
startup. Upload buffers and JSON parsing use host memory as requests arrive.

A 413 response names the byte limit that was exceeded. Some agent clients,
including OpenCode, compact their conversation after a 413. The
[context and admission settings](optimizing_performance.md#context-and-admission)
apply separately, after tokenization. There is no fixed conversion between
serialized bytes and model tokens.

### HTTP connection reuse

The server keeps an HTTP/1.1 connection open between requests. When a
request's `Connection` field lists the `close` option, as in `Connection: close`
or `Connection: TE, close`, the server sends the complete reply, which carries
`Connection: close`, and then closes the socket. One-shot replies and streams
behave the same: a stream closes after its terminal chunk has been sent. The
whole request, including its body, is read before the reply starts.

A request sent behind a closing one on the same connection is discarded without
being parsed or counted. A client that sends `Connection: close` should open a
new connection for its next request.

### GLM-5.3-Flash image requests

GLM-5.3-Flash checkpoints with compatible vision tensors enable image inputs
automatically. `/v1/models` reports `input_modalities: ["text", "image"]`.
Send PNG/JPEG/WebP data URIs in user `image_url` content parts; the
[image input guide](vision.md) gives a complete request and limits.

The startup plan reserves 1.05 GiB of vision weights and 0.33 GiB of workspace
per rank, including for text traffic. Account for this when sizing KV capacity.
Image requests reuse prefixes with matching processed pixels and geometry,
including generated continuations. With a configured prefill budget, the
engine yields between image-prefill chunks so active decodes continue.
Image requests bypass grouped prefill. Before changing a serving deployment, run
`python3 scripts/vision_api_check.py --url http://127.0.0.1:18080` on idle test
hardware, then compare rank operation streams after shutdown.
For numerical validation, stop the serving world before running the CUDA
encoder oracle; its default full-depth gate is documented in the
[image guide](vision.md#deployment-and-validation).

## Stop and inspect

`down` sends SIGINT to rank 0. New requests receive 503
`server_shutdown`; queued and active requests are cancelled at the
next scheduler boundary. Streams receive a shutdown error, then the stop
record releases peers. A signal during prefill waits for the current scheduler
pass. An independent watchdog exits with status 2 if shutdown has not completed
within 30 s, including a stuck engine, HTTP loop or teardown. A second SIGINT
or SIGTERM exits immediately with status 2 on any rank. Forced exits skip CUDA
teardown and may truncate responses. The launcher waits up to 240 s for rank 0
before handling peers and collecting logs.

`down` checks that every recorded rank has exited, including after SIGKILL.
If a rank remains alive or cannot be checked (SSH failure, unreadable process
record, or a missing helper beside an existing record), shutdown exits nonzero
and names the rank as running or `UNKNOWN`. Reachable ranks are still cleaned
up when another peer is unreachable. `down --all` continues across deployments
and reports confirmed stops separately from failures; `status --all` also exits
nonzero when a deployment cannot be checked. Neither command treats an unknown
state as proof that the cluster is down.

Starting and stopping the same deployment share a launcher lock. A concurrent
launcher is refused with a retry message, and `up --replace` does not stage or
start a replacement if shutdown cannot be confirmed. These checks remain scoped
to recorded process identities; they never kill arbitrary processes by name.

Logs and operation streams are collected under `DGPP_LOG_DIR/deployments/ID`, using
names such as `serve_r0.log` and `serve_rank0.ops`. The launcher
prints one MD5 per rank's operation stream; all ranks must match.
Old peer operation streams are removed before a new development run so
they cannot be mistaken for that run's results.
The ID hashes the absolute deployment-file path, not its model name.
Staging is similarly isolated under `DGPP_STAGE_DIR/deployments/ID`.
`dgpp-cluster paths` prints both locations. An explicit `--log-dir` is used
as-is; pass the same override to `up`, `down` and `status` (the scan that a
bare `down` or `status` runs does not look there). Process records
include owner, boot identity and start time so PID reuse cannot authorize
cleanup of another process. Keep the deployment path/site settings stable
while it is running.

Host log lines include UTC timestamps to the millisecond. Device-side bus
stall diagnostics (`BKFIN`) use GPU printf and have no timestamp.
Correlate rank logs when investigating a failure, and retain the version
and effective `config:` lines with the run artifacts.

## Install, upgrade, roll back

`scripts/release.sh` builds the release preset and packs
`dist/dgpp-<version>.tar.zst` (README's "Release and install" has the
layout); `scripts/dgpp-cluster install TARBALL --config deploy/cluster_glm-5.3-flash_nvfp4-fp8_w4.json` copies it to every node
in the config, unpacks it under `paths.release_dir` and verifies every
file against `MANIFEST.sha256`. Which release runs is named — the
config's `release` key or `up --release <version>` — and `up` then runs
`<release_dir>/dgpp-<version>/bin/dgpp-serve` on every rank, staging only
the config. An upgrade is `down`, `install`, then `up` naming the new
version; a rollback is `up` naming the previous one, which is still
installed. `dgpp-cluster releases` shows what each node has;
`dgpp-serve --version` prints a binary's version, and rank 0 puts its
version on the journal's settings record so a peer of another version
exits before its first tick rather than form a mixed world. By default a new
build selects a fresh NVMe cache binding. To keep an existing compatible
cache, record its 16-character binding from the current startup log or cache
directory and set `nvme_cache.reuse_binding` to it in the deployment before
starting the new version. Keep the setting on later upgrades and keep the
cache capacity unchanged. This bypasses automatic build/settings identity;
the model artifacts and cached-state interpretation must remain compatible.
See [reuse across upgrades](nvme-cache.md#across-restarts) for the full example
and refusal behavior. Keep the old cache directory while it is selected or
needed for rollback.

## What a node needs

- On dedicated inference nodes, we recommend
  [disabling proactive memory compaction](configuration.md#linux-memory-compaction)
  on every host. Check `sysctl -n vm.compaction_proactiveness` after
  provisioning or rebooting a node. The expected value is `0`.
- Access to the checkpoint in the Hugging Face cache (`--model ORG/NAME`
  resolves it per node). For NFS, point `HF_HUB_CACHE` at the mounted Hub
  directory and set `DGPP_HF_CACHE_MODE=shared` in `.env` before downloading.
  Rank 0 downloads once and checks the active revision on each peer over SSH.
  For gated checkpoints, pass `--token-file FILE` to the downloader with
  a private token file on rank 0. Keep that file outside the shared directory.
  Keep `DGPP_RESIDENT_CACHE_DIR` on local storage for each rank's resident
  image (about 82 GiB per rank for GLM, built on first boot).
  Set [`DGPP_NGRAM_CACHE_DIR`](configuration.md#local-n-gram-tables) to a
  local NVMe directory for DeepSeek Engram and Qwen n-gram embeddings.
  Look for `n-gram cache: staged` or `n-gram cache: verified` in each
  rank's log to confirm the file used on this boot.
- Serving runs as a normal user and does not need locked clocks. Each rank
  needs a sufficient memlock limit for RDMA registration; increasing the
  launching session or service's hard limit may require administrator setup.
  See [memory registration failures](networking.md#memory-registration-failures)
  for the systemd configuration and startup checks.
- The default peers' staging directory (`/tmp/bus4/deployments/ID`)
  lives in `/tmp`: a reboot empties it, and
  `dgpp-cluster up` recreates it. The log dir (`DGPP_LOG_DIR`,
  `~/dgpp/log`) persists.
- The journal star forms first: rank 0 listens on the journal at once and
  the peers connect to it (retrying within the rendezvous window) before
  any rank builds its model; the bus world forms after the builds, its
  connect retrying within the same 120 s window. `up` encodes that order:
  the head, then the peers as soon as the journal listens.

### CPU use of a serving rank

Each rank keeps two threads on cores of their own: the bus engine, pinned to
a fast core, and the serving thread while it decodes. On a GB10 both wait
with `WFET`, a processor instruction that holds the core in a low-power
state until the word the thread waits for is written. The thread never
leaves its core, so `top` and `/proc` report it at 100 % whether it is
working or parked. `perf stat -e cycles -t <tid>` tells the two apart: a
parked thread runs a few percent of the core's cycles.

An idle rank's engine parks once the decode graphs are captured. Every rank
logs `host waits: park on the awaited word (WFET)` at startup, and its
engine logs how many times it parked when it stops. On a CPU without `WFET`
both threads poll instead and the startup line says so. The engine then
holds a core at its full clock for as long as the rank runs.

### Memory on a serving node

The startup plan reports per-node memory use, including the KV pool and
[prefix snapshot capacity](prefix-cache.md#current-recipe-capacities).
To check a proposed deployment before starting it, resolve the site
settings and run the server's plan on the corresponding node. This
example uses rank 0 and a local release build. Set `CONFIG` to your
deployment path and use the same binary and overrides as the service.

```bash
(
  plan_config=$(mktemp) || exit 1
  trap 'rm -f "$plan_config"' EXIT
  scripts/dgpp-cluster resolve --config "$CONFIG" > "$plan_config" &&
    build-release/dgpp-serve --config "$plan_config" --rank 0 --memory-plan
)
```

On multiple nodes, use the same resolved JSON and each node's own rank.
Compare the margins on every node. A standalone plan can leave more
memory free than a live launch because the server also loads libraries
and allocates communication buffers during startup.

The memory check covers resident weights, KV and draft state, activations,
scratch, prefix cache and engine buffers. It also allows for driver
page records (1.35% of the plan) and `engine.memory_headroom_gib`.
Each rank compares the total against its own `MemAvailable`.
A refusal lists the largest allocations and the maximum `kv_capacity`
for that configuration. `--memory-plan` exits with status 0 on success
and 1 on refusal.

At load time the loader also checks the resident footprint, staging
buffers and driver page records. The GLM streaming loader releases its
checkpoint mappings as soon as the last layer reaches the device.

The server tries to lock memory before constructing the model
(`mlockall` with `MCL_CURRENT | MCL_ONFAULT`) as a safety net against
swap-in faults during generation. The kernel locks each page on first
use, so unused CUDA library pages stay on disk. The lock is optional.
In a 1,000-step comparison, disabling it left p99 at 46 ms with no
stalls or swap traffic. The server logs a finite `RLIMIT_MEMLOCK`.
`DGPP_MLOCK=off` skips the lock attempt. RDMA registration still
requires a sufficient memlock limit.

To prevent swap for every serving rank launched by `dgpp-cluster`, use:

```bash
DGPP_NO_SWAP=1 scripts/dgpp-cluster up --config deploy/cluster_glm-5.3-flash_nvfp4-fp8_w4.json
```

Set `DGPP_NO_SWAP=1` in the site's `.env` to retain this policy across launches.
The setting is resolved and forwarded to every rank. Existing processes need
to be restarted to enter the protected scopes.

The launcher runs each rank, and its preflight/status version probes, in a
systemd user scope with `MemorySwapMax=0`.
This requires a working systemd user manager and the cgroup v2 memory
controller on every node. Enable lingering for the serving account on each
node so its user manager, and the serving scope, survive SSH logout:

```bash
sudo loginctl enable-linger "$USER"
loginctl show-user "$USER" -p Linger  # must report Linger=yes
```

A failed scope creation does not fall back to
an unprotected launch. OS swap remains enabled for other processes.

The initial `MCL_CURRENT` pin covers only mappings present before model
construction. Later host allocations can still be swapped during reclaim,
even without a growing heap. The scope limit covers those allocations too.
It does not replace the memory plan or its headroom requirement.

**Decode stalls with zero rank swap.** On a Spark, the CPU and GPU share
memory bandwidth. When Linux rearranges pages in the background, one
rank's GPU work can slow down and the other ranks can spend the extra
time waiting in collectives. The [four-rank Ergo trace](experiments/ergo-decode-profile.md)
shows how to tell this apart from a slow link. Compare the following on
each node before and after a steady decode interval, excluding startup.

```bash
sysctl vm.compaction_proactiveness
grep -E '^(compact_daemon_migrate_scanned|compact_stall|pgmigrate_success) ' /proc/vmstat
```

The campaign runner records these values under `host_vm` in the existing
before and after rank snapshots when the kernel exposes them. The
snapshots include warmup and the other probes between the two readings.
These counters cover the entire host. A rise in daemon scans is a reason
to check timing. It does not prove that a scan delayed a particular step.
If proactive compaction is enabled on a dedicated node, follow the
[host setup and rollback instructions](configuration.md#linux-memory-compaction).
The policy is independent of `DGPP_NO_SWAP`. Linux can still compact
memory to satisfy allocations when proactive scans are disabled.

Check for maintenance on **every** node if delays persist with the
setting at zero. During one Ergo run, staggered package checks and DGX
Dashboard update queries overlapped page migration and slow decode.
Compare `journalctl --utc -u apt-news.service -u esm-cache.service -u packagekit.service`
with the request window. On hosts running the dashboard, sample
`systemctl show -p CPUUsageNSec dgx-dashboard-admin.service` at both
ends of the window. Schedule latency-sensitive runs outside those checks.
Their timing can differ across ranks and change after a reboot.

**GLM-5.3-FP8 context memory.** With per-forward activations sized to the
prefill chunk (2,048 rows) rather than the context, the memory that grows
with `kv_capacity` is the KV cache pool (12 layers including the draft
block; 12.4 KiB per token in bf16, 6.2 KiB in fp8, 3.5 KiB in fp4, index
cache included) and the draft block's per-position hidden cache (8 KiB per
token per request slot: 32 KiB per token at `max_concurrency` 4), about
44 KiB per token all told at the production shape in bf16. On a 121 GB
node, available context also depends on draft weights, request slots,
cache format and arena size. Use the startup plan for the configured limit.

### Prefill and admission metrics

Use the [tuning guide](optimizing_performance.md#prefill-and-streaming) to
compare scheduling choices and the [prefill settings](configuration.md#prefill-scheduling)
to configure them. At startup, the log identifies the resolved policy
as adaptive or fixed. During service, rank 0 reports the following in
[`/v1/metrics`](openai-compatibility.md#metrics-and-prefill-progress).

| Field | What it records |
|---|---|
| `service.admission` | Effective reservation policy, prefill budgets, early admission and latency targets |
| `service.requests_shed` | Refusals on entry or admission |
| `service.requests_shed_pool` | Requests cut short on KV exhaustion under `grow` |
| `service.latency_target_misses` | Counts of `first_token` and `decode_gap` target misses |
| `scheduler.prefill_chunks.adaptive_limit_tokens` | Selected prefill limit, zero for fixed budgets |
| `scheduler.prefill_chunks.decode_pass_ms` | Estimated time spent decoding that the controller deducts from the available time |
| `scheduler.prefill_ms` | Elapsed engine prefill time, counting shared work once |
| `scheduler.prefill_request_ms` | Sum of individual request waits during prefill, including time between chunks |

Use [Prometheus histograms](openai-compatibility.md#prometheus-exposition)
for the distribution of waits and gaps. The
[prefix cache counters](prefix-cache.md#measuring-prefix-reuse) cover
reuse and retention. Compare cumulative counter changes over the same
interval within a single server run.

Within `scheduler.prefill_chunks`, `steps` counts budgeted advances,
`budget_tokens` measures the work offered, `available_tokens` caps each
prompt's share at its remaining length and `computed_tokens` records
actual work. A group of prompts counts once. These counters exclude
decode rows and full-prompt prefills.

Compare `computed_tokens` with `available_tokens` to exclude the unused
portion of a final chunk. Snapshot boundaries, alignment and workspace
limits can reduce the amount completed. Comparing with `budget_tokens`
also includes capacity left over when prompts finish.

Logical and computed prompt-token counters advance with each chunk,
including cancelled partial work. Their difference counts tokens
attached from the cache. [Shared execution](continuous-batching.md#current-shared-execution-and-policy)
explains how queued arrivals share progress with active requests.

#### Earlier workload comparisons

On four nodes running Qwen3.8-Flash-Next FP8, a 1,000 ms decode-gap
target kept mixed and sustained elapsed time within 1% of the 3,000 ms
target. The longest pause in an existing stream fell from 1.8 s to
0.5 s and an arrival's first-token wait halved. In that comparison,
targets of 500 and 300 ms cost about 4% and 8% of sustained throughput
respectively. The [mixed-prefill investigation](continuous-batching.md#mixed-prefill-controller-investigation)
covers separate tests and subsequent scheduler changes.

An October 2026 field report on one Spark with Qwen3.8-Flash-Next NVFP4
described idle prefixes being evicted with four to six agents. OpenCode
requested 32,767 output tokens per call. The operator reported that moving
to FP8 KV and doubling the pool nearly eliminated those losses. In a separate
October 22 comparison with BF16 attention (two boots per mode, prompts
of 6K to 104K tokens and 256 output tokens), decode stayed around
39 ms per pass and prefill took 14–20% longer with FP8 storage.
See the [attention settings](configuration.md#attention-precision) for the
separate choice of arithmetic and the [agent example](prefix-cache.md#agent-conversations)
for a comparison of snapshot retention on one Spark.

### Monitoring unfinished requests

Client disconnects are counted when the HTTP connection closes; retirement
occurs at the next scheduler boundary. With full-prompt admission enabled,
that boundary may be minutes away. Automatic chunking bounds the work between
cancellation checks in tokens, not elapsed time. It interleaves existing decode
requests and eligible queued text. Admission still requires a free slot,
the physical KV reservation and an aligned share of the selected budget.
The `starting prefill` log precedes model work; `admitted to slot` marks its first
token, after prefill has completed.

For a suspected hang, retain both ranks' logs and op streams, the exact request
and whether it connects directly or through a proxy, and repeated `/metrics`
snapshots. Compare `prefill.requests[].processed_tokens`,
`scheduler.snapshot_age_ms` and `service.pending_cancellations`. Pool counters
are scheduler snapshots and can stay unchanged during synchronous prefill.
Capture all-thread host backtraces on every rank before stopping the world.
Bulk stall dumps name the active pool and report posted/staged/expected stripes
per peer and retired/posted TX pairs. Their gate counter counts retries; zero
is not evidence that the gate was never reached. A 500 ms stall dump is diagnostic,
not a timeout. Serving uses a 120 s bus completion watchdog and a 60 s reducer
wait; the latter now also covers stream completion after the GPU's done stamp.
The bus watchdog shares its progress thread and does not cover model CUDA waits
outside a collective. Rank 0 therefore also runs an independent **120-second
engine progress watchdog** once serving starts. It observes scheduler passes,
advancing prefill token positions and successful multi-rank collective completions
using atomics, without calling CUDA or taking
the service, metrics or logging locks. An in-flight pass that stops making
progress exits with status 2 without engine teardown; the closed journal makes
the peers exit too. Clients receive a closed connection on this emergency path.
No termination signal is needed. Journal broadcasts and
stats publication are inside the monitored work scope. Idle serving has no time
limit. A full-prompt prefill can exceed 120 seconds while its internal chunks
continue to advance; an individual chunk can also exceed the deadline while
its collectives complete. Submissions, repeated polling and failed collectives
do not reset the deadline. Single-rank execution still relies on completed
chunks and scheduler passes. Startup/model loading is outside this watchdog's scope.

This is a fatal backstop, not recovery of a failed CUDA context: an external
supervisor must restart the service. The separate 30-second shutdown deadline
still applies after a termination signal. Neither watchdog identifies why the
underlying operation stopped progressing; retain the incident evidence above.

Use `scripts/serve_prefill_interference.py HOST PORT --json-out RUN.json`
on an otherwise idle server to compare the longest client update pause
with the budget disabled and enabled. Keep the same tag and prompt size
in matched fresh-server runs so the long prompt has no cached prefix.

### Drafting and verification

The [tuning guide](optimizing_performance.md#speculative-decoding)
covers the effects of draft depth on generation. Check the
[draft configuration](configuration.md#speculative-decoding) and
[expert format](configuration.md#weight-storage-and-placement) against
the checkpoint. The server reports the number of decode rows at startup.
Deeper verification and more simultaneous requests can both increase
this number and the graph memory needed.

For example, Qwen graph serving with 16 slots and MTP depth 3 uses
64 verification rows. Its 46 graph variants per depth leave no room for
the second depth needed by a schedule within a 64-variant limit. That
configuration requires `engine.mtp_schedule` set to `false`.

Qwen's 17-64-token decode walks use kernel-only BF16 lowering,
including the BF16 sites retained by `dense_weights: "fp8"`. This avoids
cuBLASLt memset nodes at real tensor-parallel shard shapes. Decode walks
of at most 16 tokens and prefill retain their existing dispatch, including
MTP hidden projections with multiple matrix rows per token.

With [adaptive verification](configuration.md#adaptive-verification-depth),
compare the replays per depth in the shutdown log and the
[speculative decoding counters](openai-compatibility.md#speculative-decoding-counters).
The [DeepSeek-V4.1 measurements](measurements.md#deepseek-v41-flash-deepseek-aideepseek-v41-flash-serving-on-four-nodes-2026-09-14)
illustrate the cost of each additional row. The [decode mode comparisons](benchmarks.md#decode-modes)
cover the tested deployments.

In an earlier comparison (September 6, 2026, one greedy request,
300 tokens), plain decode took 31.5 ms per step. Depth 1 took 42–43 ms
and depth 2 took 54–56 ms. The second draft was accepted on 45% of
prose, 56% of JSON and 65% of code attempts. Moving from depth 1 to
depth 2 lowered the prose rate by 4% and raised the code and JSON rates
by about 4%. This illustrates why draft comparisons use several prompt
classes.

### Model execution options

The [KV storage format](configuration.md#kv-formats)
and [attention precision](configuration.md#attention-precision) are
separate settings. Rank 0 distributes the choices to all peers. See
the [Flash-Next cache implementation and validation](qwen_fp8_kv_plan.md)
and [27B model card](model_cards/Qwen3.8-27B-NVFP4.md) for comparisons
with different formats.

Check the [prefill settings](configuration.md#prefill-computation-and-precision)
before comparing runs. Precision changes can alter the answers as well as
the time to first token. Use the same settings on all ranks. Changes to
arithmetic can also change the [NVMe cache binding](nvme-cache.md#across-restarts).

- On DeepSeek-V4.1, [bounded and exact prefill](deepseek_v41_flash_plan.md#18-prefill-under-the-ced)
  differ in how much of the prompt the decoder processes. The
  [index budget](configuration.md#deepseek-v41-index-budget) also affects
  how much history each query can use during generation. The
  [1017 model card](model_cards/DeepSeek-V4.1-Flash-1017.md#the-indexer-budget)
  compares two budgets at short and long contexts.
- The [Qwen3.8 AutoRound comparison](qwen38_autoround_int4_plan.md#615-the-accuracy-trades-as-deployment-keys-2026-09-30-round-20)
  reports cold prefill and quality for each change in arithmetic.
  On the Qwen4 family, `engine.prefill_fp8_experts` also changes the
  weights read during generation.

Use [advanced kernel tuning](configuration.md#advanced-kernel-tuning) to
pin an implementation for a controlled comparison. These choices belong
in the deployment JSON.

In tests with automatic GPU clocks, decode ran at 2,400–2,560 MHz and
step times matched the runs with locked clocks. When comparing logs
across nodes, `scripts/fabric_run.sh --node-probe` records each node's
clock offset for the run.

### The NVMe cold tier

With `nvme_cache.enabled`, the prefix entries memory evicts are kept in a
preallocated slab on each node's local NVMe and restored for later matching
requests. Startup refuses to boot when the slab's directory, free space or
minimum size does not fit, on every rank and under `--memory-plan`.
[The cold tier](nvme-cache.md) describes what is kept and how it moves.

Watch `nvme_cache` in `/v1/metrics`. `pages_used` against `pages_total`
says how full the slab is, `evictions` that retention is at work,
`spill_skipped` that an entry found no room, and `restore_failed` that a
read came back wrong on some rank, which the world treats as a cold miss. A
stalled operation is logged after 30 s without progress and fails after
`op_timeout_s`.

The slab persists across restarts under a directory named by the build
version, checkpoint, effective settings and slab geometry. A build or
settings change selects a new directory by default. Set
`nvme_cache.reuse_binding` to the existing binding to retain a compatible
cache across those changes; the file format, geometry, checksum and
cross-rank checks remain active. Explicit reuse refuses startup if the
selected cache cannot be adopted, leaving its files intact. After a
successful start, `nvme_cache.adopted` reports the retained entries.
Startup names other binding directories and their sizes; remove only caches
that are no longer selected by a deployment or needed for rollback.

### The resident image cache

The first start of a resident rank builds its layers from the checkpoint
(slice, stage, dequantize, pack) and writes the finished device bytes to
`~/.cache/dgpp/resident/<key>.img` on that node (~82 GiB per rank for GLM;
the key covers the checkpoint's shard headers, `config.json`, world, rank,
head sharding and the loader's format version; a `payload` note beside it
holds a fingerprint of sampled weight bytes from every shard, because a refined release can
re-ship the same tensors in the same shards byte-identical in header and
config — DeepSeek-V4.1-Flash-1017 against V4.1-Flash, 2026-10-18 — and an
image whose note disagrees is discarded and rebuilt rather than restoring
the other checkpoint's layers; an image from before the note adopts the
checkpoint it next opens with). Later starts stream that image with O_DIRECT.
Earlier GLM measurements with payload verification disabled reached readiness
in 15–25 s against roughly 4.5 minutes from the checkpoint; those timings do
not include the default verification pass. The boot digest is cached beside
the image (`<key>.digest`).

Every startup validates resident-image offsets, alignment and file bounds.
Each restored layer must match the size computed by the loader and, by default,
its stored payload fold before any bytes are uploaded. Missing, malformed,
unreadable or corrupt layers are rebuilt from the checkpoint and recached;
other valid layers can still restore. These checks do not run during inference.
The payload fold adds a pass over the restored bytes in host staging without
another weight allocation. Set `DGPP_RESIDENT_CACHE_VERIFY=0` to skip that pass;
unset, empty and other values keep verification enabled. Metadata and size
checks always apply. The launcher propagates this setting from `.env` or the
exported environment to every rank.

The first boot after a change that invalidates the images (a loader
format version bump or a new checkpoint) rebuilds every rank's image from the
checkpoint, and the ranks finish at different times (rank 0 in ~100 s,
the peers in ~155 s on the hybrid). `dgpp-serve`'s first collective has a
~57 s deadline, so that boot can fail with `boundary reduce ... collective
consumer exited on deadline` while the peers are still building — their
images are still written. Boot again (the images restore in ~15 s), or
run `glm_gen_check` once on the fabric first, whose rendezvous waits.

```
DGPP_RESIDENT_CACHE=off            disable (always build from the checkpoint)
DGPP_RESIDENT_CACHE_DIR=/path      put the images somewhere else
DGPP_RESIDENT_CACHE_VERIFY=0       opt out of payload verification (enabled by default)
```

To force a full rebuild, stop the deployment and remove the matching
`<key>.img` and its `<key>.*` notes on each rank, including the digest,
payload fingerprint and any Qwen FP8 head sidecar. The loader logs the
image path and the number of layers restored and captured. Use a separate
cache directory or clear those files when updating weights in place.
Edits between the sampled windows can leave the layer fingerprint unchanged.

`scripts/fabric_run.sh --node-probe` samples each node's reclaim/swap/GPU
counters at 1 Hz for the run; `scripts/fabric_xrank.py LOGDIR` reads the
fetched logs and reports host gaps, stall windows, and step distributions per
rank.

## When a rank dies

There is no failover: any rank's death fails the service, quickly and
loudly, and the world is restarted (v1's failure semantics; built and
drilled 2026-09-05).

- **A peer dies.** Rank 0's journal watch sees the peer's connection close
  within ~100 ms (a peer never writes on the journal, so a readable
  connection is a close or a reset) and fails the service: every live
  stream gets the tokens the service had committed, then an
  `engine_failure` error event naming the dead rank and `[DONE]`;
  one-shots and later requests get 503 `engine_failure`; `/health` turns
  503 with the reason; rank 0 writes its op stream and exits with
  **status 2** once the answers are out (3 s grace). The other peers see
  rank 0's journal close — inside a tick, through their own watch — and
  exit with **status 3**. Measured on the fabric: rank 0 out 0.6 s after
  the kill, every rank gone within 3.2 s.
- **Rank 0 dies.** Clients see their connections close (nobody is left to
  write an event). The peers exit through the journal EOF (between ticks)
  or their in-tick watch (status 3) — every rank gone within 2.6 s in the
  drill.
- **A rank goes silent** (a node powered off: TCP does not close). The bus
  watchdog fails the in-flight collective after its deadline and throws
  into the same failure path.
- **Committed state is never touched.** The step in flight never completes
  on any rank, so nothing after the last completed step is committed
  anywhere, and every token a client received was committed on every
  rank. After a restart, the same prompt at temperature 0 reproduces the
  committed tokens as a prefix of its answer (the drill checks exactly
  this).

Stop the deployment with `scripts/dgpp-cluster down --config deploy/cluster_glm-5.3-flash_nvfp4-fp8_w4.json`,
then restart with `scripts/dgpp-cluster up --config deploy/cluster_glm-5.3-flash_nvfp4-fp8_w4.json`.
Cleanup only targets recorded processes belonging to that deployment; it
does not sweep arbitrary server processes. No boot-time service units are
installed, so an operator or external supervisor must start the service.

The drill: `scripts/serve_failure_drill.sh <victim rank> [clients]` boots
the world, streams from three clients, kills the victim with `kill -9` at
a random moment, and checks every claim above, then restarts and replays
the prompts. Its artifacts land under `build-ci/fabric-runs/failure_drill_*`.

## Checking that the world is healthy

- **At a glance, every 10 s:** each rank's log carries one aggregate line
  per interval while the world is busy (and one closing line of zeros
  when it goes quiet):

  ```
  stats: rank 0 | 10.0 s | decode 30.9 tok/s, 31.4 ms/tok, 54.6 ms/step (178 steps / 309 tok, 97 % of wall) | mtp 1.74 tok/step/req, accept p1 74 % | prefill 1 prompt / 4515 tok, 305 tok/s, 2.36 ms/tok, 10637 ms avg (72 % of wall), 13236 tok cached (1/1 hit) | live 1, queued 0 | pool 498/3072 blocks (16 %) | prefix cache 17/43 entries | requests +1 (shed 0, cancelled 0)
  ```

  Decode comes first. `tok/s` is what the interval delivered (idle time
  included); `ms/tok` is the pace while decoding (step time over the
  tokens generated); `ms/step` is the decode pass's time as the engine
  saw it. Under pipelined replay this is the interval between verdicts.
  The `mtp` group reports tokens per request-step (1 to 1 + depth) and
  acceptance by draft position. For example, `accept p1 74 % p2 61 %`
  reports first-draft acceptance and second-draft acceptance after the
  first was accepted. Depth 1 reports only `p1`.

  Prefill's tokens are the ones computed (an attach skips the rest,
  `cached`), and the two `% of wall` shares say where the engine thread's
  time went — together they approach 100 % when it is saturated. A peer's
  line carries the same counts with its own timings and no request
  counts. Every retire line carries the request's own numbers —
  `retired (eos): 327 tok in 35.7 s — prefill 7995 tok (0 cached) in 5662
  ms; decode 326 tok / 183 passes in 30.0 s: 10.9 tok/s, 92.1 ms/tok, 164
  ms/pass, 1.78 tok/pass` — where a pass is shared with every other live
  request, so `ms/pass` is the pace that request saw (the clock starts at
  admission; the queue wait is the service's `ttft` in `/v1/metrics`). A
  prefix cache miss is explained on its own INFO line at admission
  (2026-09-07): `prefix cache miss — 41 cut(s) probed against 42 entries;
  the nearest entry (position 62432) shares the first 812 of the prompt's
  64803 tokens (the prompt changed there)` — a divergence inside the
  system prompt (an agent client injecting a saved memory, a compacted
  history) reads differently from one at the previous answer; "the cache
  is empty", "a different prompt from its first token" and "a prefix of
  that entry: no entry at this prompt's own cuts" name the other cases,
  and when the conversation's own entry was pushed out the line says so
  instead — `an entry at this prompt's cut 2896 was evicted (5
  eviction(s) ago, last used at tick 1180, now tick 1412; the arena holds
  7 slots)` — from a ring of the last 256 evicted entries' prefix hashes,
  which is what separates an arena too small for the streams and their
  side requests from a client that changed its prompt. With
  [shared reads](prefix-cache.md#openings-read-once) enabled,
  `request '…' waits for the snapshot of its N-token opening` marks the
  start of a wait. Check the subsequent attach or the response's
  `usage.prompt_tokens_details.cached_tokens` to confirm reuse. The decisions
  themselves (attach, snapshot, close,
  evict, rolling, hop) ride the op stream `down` fetches, one `X <op> <id>
  <position> <slot>` line each, so the arena's contents at any request can
  be replayed after the fact.
  The per-tick lines
  (a line per generated token, the bus's three per-window lines, the
  prefix cache's per-decision line, the adaptive engine's mode switches)
  sit at DEBUG since 2026-09-06 (`DGPP_BUS_TIMELINE=1` brings the bus's
  three per-window lines back at INFO on their own — the per-tick lines
  perturb the collective skew they measure; `DGPP_PIPELINE=0` turns the
  pipelined replay off — every replay settles right after its launch, the
  pre-2026-09-06 step — `DGPP_PIPELINE_TRACE=1` logs each launch and
  settle, `--mtp-schedule-fixed-lambda` (config `mtp_schedule_adapt: false`) holds
  the scheduled verify depth's λ at the configured constant instead of the
  adaptive EWMA (journaled as `msad`), `DGPP_DSV41_DENSE_GEMV=1` makes a DeepSeek-V4.1-Flash world take
  the 4-row GEMV chunks for its dense decode projections and head instead
  of the streaming tensor-core GEMM (the A/B switch; tolerance-equal
  forms, transcripts reorder — set it on every rank, the boot reads it at
  model construction), `DGPP_DSV41_EAGER_FOLD=1` makes a DeepSeek-V4.1-Flash world fold its
  eager walks through the host-driven reducer instead of the stream-ordered
  one (plan D9; the A/B switch, a site setting since 2026-09-14),
  `DGPP_DENSE_GEMV_ROWS=n` (default 4; a site setting
  since 2026-09-14, forwarded to every rank) is the other families' dense
  lowering bound — rows up to n take the GEMV chunks, bf16 rows above
  cuBLASLt's algorithm, fp8 rows above the streaming tensor-core GEMM to 256
  rows. Qwen's 17-64-token decode walks keep BF16 products kernel-only regardless
  of this bound. A value of 256 restores the pre-2026-09-14 lowering (every decode row count
  through the chunks) for an A/B, and `DGPP_SYNC_EAGER=1` makes an eager row — a prefill chunk,
  the sampled fallback's verify and re-draft — synchronize after every
  stage and validate its selection list before the attention, naming the
  stage a fault came from; the fault hunt's knob, not for serving) — the one-hour soak had written 307,000
  lines (40 MB) per rank at INFO, none of them aggregate; the same load
  now writes ~130 lines per minute, the per-request admitted / retired /
  deferred / cancelled lines and the stats line. `DGPP_LOG_LEVEL=debug`
  restores the rest; `scripts/serve_pace.py` and `scripts/fabric_xrank.py`
  read those lines and need it.
- **Continuously:** every tick record on the journal carries rank 0's
  running fold of its op stream (`od`) and, with the prefix cache on, of
  its cache decisions (`pd`). A peer whose own fold differs dies at once
  with the tick number (`journal: op-stream divergence at tick N`), and
  rank 0 then fails the service as for any dead peer. A quietly diverged
  rank therefore cannot serve for more than one tick.
- **At shutdown:** `down`'s four md5s (the procedure). They are the same
  evidence, post-mortem.
- **Per request:** `GET /metrics` (also available at `GET /v1/metrics`
  for backward compatibility) — JSON counters for requests, sheds, cancellations,
  failures, the admission policy, the prefix cache (entries, hits, tokens
  saved, hop snapshots, the TTFT split by hit and miss), the NVMe cache
  (`nvme_cache`: pages used and total, entries and block records, spills
  and restores begun / committed / failed, tokens restored, disk evictions,
  ops in flight, bytes moved and average op times), sampling
  fallbacks. `scheduler.spec_decode` reports cumulative MTP draft rounds,
  attempted and accepted draft tokens, and per-position counters; see the
  [counter definitions](openai-compatibility.md#speculative-decoding-counters)
  before calculating acceptance rates. `prefill.requests` reports each active
  prefill's prompt, processed, cached, computed and remaining tokens, updated at chunk boundaries even
  during a synchronous prefill. `scheduler.snapshot_age_ms` reports the age of
  the remaining scheduler/pool counters. See the
  [metrics contract and monitoring command](openai-compatibility.md#metrics-and-prefill-progress).
  Both metrics paths return `application/json`. `GET /metrics/prometheus`
  serves the same counters in the Prometheus
  [text format](https://prometheus.io/docs/instrumenting/exposition_formats/),
  with TTFT, queue, prefill, decode, end-to-end, inter-token and step-time
  histograms (the
  [family list](openai-compatibility.md#prometheus-exposition)); scrape rank
  0 for the service; with `ports.metrics` set in the deployment JSON, each peer serves its own
  `dgpp_rank_*` step, prefill and pool meters on that port of its node
  address ([per-rank families](openai-compatibility.md#per-rank-families)).
  `GET /health` is `{"status":"ok"}` while the engine lives.
- **Under load:** `scripts/serve_soak_run.sh MINUTES OUT_DIR` boots the
  world with the production knobs, starts `scripts/node_probe.sh` on every
  node, runs `scripts/serve_soak.py` (multi-turn chat, long generations,
  client cancellations, bursts above the queue bound), stops the world and
  prints the four op-stream md5s, the `STALLED` counts per rank log (the
  bus's stall witnesses — none in a healthy run) and each node's reclaim,
  swap and throttle sums; the soak's own summary gives TTFT and decode-pace
  percentiles per 10-minute window, the status counts and the prefix
  cache's line.
- **The other evidence procedures:** `scripts/fabric_prefill_repeat.sh OUT
  LEN...` (the steady-state prefill at each length with the four-way ids
  md5), `scripts/fabric_mtp_classes.sh OUT CLASS...` (MTP acceptance per
  prompt class), `scripts/serve_prefix_curve_sweep.sh OUT "GIB..." "C..."`
  (the prefix cache's capacity curve, one boot per point),
  `scripts/serve_failure_drill.sh VICTIM` (the kill −9 drill), and
  `scripts/serve_api_check.py HOST PORT` (the request fields — `stop`,
  `n`, `logit_bias`, the usage details — against a running world).

### Decode graph batch counters

`GET /metrics` and `/v1/metrics` expose `scheduler.decode_batch` in the
scheduler's published snapshot. `last_slots` is the capacity of the last
launched graph, `last_active` is the number of requests in that launch, and
`last_rows_per_request` is its verification width. These fields start at zero
and retain the last launch while idle or prefilling; use `scheduler.active`
and `scheduler.queued` for current occupancy.

`replays`, `rows` and `padded_rows` accumulate successful graph launches since
engine construction. A six-slot graph with five requests and two verification
rows per request adds one replay, twelve rows and two padded rows. Speculative
draft-chain work is excluded; rejected draft tokens are not padding.
`replays_by_slots` counts launches by graph capacity, with keys `"1"` through
`"16"`; bucket `"1"` includes scalar fallback. All sixteen buckets are always
present, even for engines with fewer slots, to keep the shape stable for
scrapers across deployments. Zero buckets do not establish which graph
families an engine supports. Non-graph engines report zeros.

For an interval, divide the increase in `padded_rows` by the increase in `rows`
when that denominator is positive. This measures verification-row padding,
not GPU time or utilization. Read the serving rank's counters once rather
than summing identical work across ranks. Launch counters do not assert GPU
completion; `snapshot_age_ms` describes the publication delay.

Graph capacity depends on the highest live slot as well as the number of
requests. With the default batching threshold, live slots 0 and 3 in a
four-slot engine require the four-slot graph even though only two requests
are active. The histogram records that capacity; it does not distinguish a
full graph from a sparse one. Use the row deltas to measure padding over a
representative traffic interval. The retained last-launch fields alone cannot
establish how often sparse launches occur, and an idle interval with no new
rows has no padding fraction. A server without `scheduler.decode_batch` needs
a newer binary; missing counters do not mean zero padding.

For draft attempts and acceptance, see the
[speculative decoding counters](openai-compatibility.md#speculative-decoding-counters).
Those count request verification decisions, excluding graph padding; rejected
drafts and padded rows measure different work.

## Ports and processes

| what | where |
|---|---|
| HTTP (rank 0) | 18080 |
| bus rendezvous | 29970 (rank 0 listens; peers connect) |
| admission journal | 29971 (rank 0 listens; peers connect and send `hello <rank>`) |
| peer binary, config and logs | `<stage_dir>/dgpp-serve`, `<stage_dir>/cluster.json`, `<stage_dir>/serve_r<rank>.log`, `<stage_dir>/serve_rank<rank>.ops` (fetched into the log dir by `down`) |
| rank 0 log, pid and op stream | `<log_dir>/serve_r0.log`, `<log_dir>/r0.pid`, `<log_dir>/serve_rank0.ops`, written as the run records it (flushed at every retire) |
| exit statuses | 0 orderly stop; 1 a startup or contract error (a configuration that differs from rank 0's included); 2 rank 0 after an engine failure or any rank after forced shutdown; 3 a peer released by its in-tick watch |

### Compact graph batch mappings

`engine.compact_batches` defaults to true. Fixed-depth native graph execution
places active requests in the smallest available bucket permitted by the layer
executor's numerical contract. The shared session core and legacy GLM facade
use `GraphBatchMapping` for feed gathering, request-row metadata and speculative
commits. A finished reader can leave a hole between live decoder slots without
forcing subsequent decode to execute that empty slot.

Qwen4Exp's numerical contract preserves its physical dispatch range:
graphs of at most sixteen verification rows retain their width.
Wider graphs can shrink within the 17–32-row or above-32-row range, preserving
the FP8 split-K reduction boundary. For example, two live requests in slots 0
and 15 at MTP depth 3 use twelve groups (48 rows) instead of sixteen groups
(64 rows); a 32-row graph can still shrink to six groups (24 rows). Slots
outside every physical family retain scalar fallback. This conservative policy
avoids numerical changes from crossing kernel boundaries. Persistent KV,
recurrent/conv and prefix-cache state stays in the physical request slots; only row mappings and token feeds
are staged. Sampling RNG/counts/bias/proposals remain indexed by physical
request ID. Graph masks and verdicts are indexed by compact batch group.
The mapping is double-buffered per graph family for pipelined replays.

Setting it to false retains the physical-prefix policy. Rank 0 journals the setting
and peers adopt it before graph construction; it is not read from the
environment. Confidence-scheduled verify depth and block-draft graphs retain
physical mappings; their draft/schedule protocols do not support mapped rows.
This changes neither model capacity nor the set of graph bucket sizes.
