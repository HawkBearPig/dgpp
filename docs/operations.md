# Operating DGPP

DGPP runs one `dgpp-serve` process per node. Rank 0 serves HTTP and
coordinates requests through the admission journal; peers follow the same
scheduler operations. The examples below use GLM-5.3 on four Sparks.
Other model templates use the same launcher with their own memory and
engine settings. See the [configuration reference](configuration.md) for
settings, defaults and their effects.

The [Muse Glimmer templates](model_cards/Muse-Glimmer-1.5-30B-NVFP4.md)
use BF16 KV and the NVFP4 assistant checkpoint on every rank. Use native
activations for Meta NVFP4. The [NVFP4A16 Hybrid](model_cards/Muse-Glimmer-1.5-30B-NVFP4.md#nvfp4a16-hybrid)
templates select BF16 activations and lossless BF12 vocabulary storage.
The two-bit screen selects proposals for target verification.
Use `reasoning_effort` on chat requests. The template rejects
`enable_thinking`.

The [NemoChonk Flash template](model_cards/NemoChonk-Flash-422B-A24B-Preview.md)
uses Mistral's consolidated shards and Tekken tokenizer. Allow room for
a local resident image of about 66 GiB per rank during initial staging.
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

Set `engine.repetition_penalty`, `engine.frequency_penalty` and
`engine.presence_penalty` in deployment JSON to change the defaults for
requests. For example:

```json
"engine": {
  "repetition_penalty": 1.1,
  "frequency_penalty": 0.2,
  "presence_penalty": 0
}
```

Process flags override deployment defaults; request fields override those
served values. Requests that omit a field or set it to null inherit its
default. Check `/v1/models` for the effective values. Every rank receives
the effective request parameters, including greedy requests without logprobs.

The host sampler automatically skips neutral penalty preparation after
these overrides are resolved. Requests with active penalties keep the
original calculation. See [sampling configuration](configuration.md) for
ranges and the numerical contract. This reduces work in affected host
sampling calls; it establishes no end-to-end serving throughput gain.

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

| template | deployment |
|---|---|
| `cluster_glm-5.3-flash_nvfp4-fp8_w4.example.json` | GLM-5.3-Flash NVFP4/FP8 hybrid, four nodes, MTP depth 1, bf16 latent cache, 768K context, an 8 GiB prefix arena |
| `cluster_glm-5.3-flash_nvfp4-fp8_w2.example.json` | the same hybrid on two nodes, FP8 latent cache, 132K context on four request slots (160K with `--bf16-weights checkpoint --kv-capacity 163840`) |
| `cluster_qwen-3.8-flash-next_fp8_w{2,4}.example.json` | Qwen FP8 with MTP depth 1, four or two nodes |
| `cluster_qwen-3.8-flash-next_nvfp4_w{1,2}.example.json` | Qwen NVFP4 on one or two Sparks, MTP depth 1, dense projections FP8 at load, mapped n-gram table; the single-Spark example selects a 256K shared pool and 4K busy/idle prefill |
| `cluster_qwen-3.8-flash-next_nvfp4-radixark_w{1,2}.example.json` | RadixArk Qwen NVFP4 on one or two Sparks; the single-Spark recipe selects MTP depth 2, grow admission and 4K busy/idle prefill |
| `cluster_qwen-3.8-flash-next_nvfp4-swift15_w2.example.json` | Community Swift 1.5 NVFP4 conversion on two Sparks: MTP4 with BF16 fused draft experts, mapped n-gram table, FP8 dense projections, four slots and a 1M-token shared BF16 KV pool; [serving notes](model_cards/Qwen3.8-Flash-Next-Swift1.5-NVFP4.md) |
| `cluster_qwen-3.8-flash-next_nvfp4-qad_w1.example.json` | the QAD export of Qwen3.8-Flash-Next (local-inference-lab) on one Spark: MXFP8 dense stack and shared experts as shipped, the NVFP4 n-gram table resident, MTP depth 1, 128K shared pool |
| `cluster_glm-4.7_nvfp4_w4.example.json` | GLM-4.7 NVFP4, four nodes, MTP depth 1 |
| `cluster_glm-5.3_int4-int8_w4.example.json` | the full GLM-5.3 (int4/int8 RTN), four nodes, MTP depth 1, eight request slots, 100K bf16 context (120K with `--bf16-weights checkpoint --kv-capacity 122880`), the embedding vocab-sharded |
| `cluster_glm-5.3_nf4i8_w4.example.json` | the full GLM-5.3 in the NF4I8 GPTQ H32 g128 checkpoint (codebook experts, int8 attention and shared expert), four nodes, MTP depth 1, eight request slots, 272K fp8 context, the embedding vocab-sharded |
| `cluster_glm-5.3_mixed346_w4.example.json` | the full GLM-5.3 in the Mixed346 GPTQ H32 A8 g128 checkpoint (3/4/6-bit codebook experts with int8 activation codes, 116 int4 fallback experts, int8 attention and shared expert), four nodes, MTP depth 1, eight request slots, 272K fp8 context |
| `cluster_deepseek-v4.1-flash_mxfp4-fp8_w4.example.json` | DeepSeek-V4.1-Flash as shipped, four nodes, six request slots, DSpark depth 4 with the scheduled verify depth, the bounded prefill, 128K context |
| `cluster_deepseek-v4.1-flash-1017_mxfp4-fp8_w4.example.json` | DeepSeek-V4.1-Flash-1017 (the refined weights, the same architecture) as shipped, the V4.1-Flash shape; the indexer budget is a key (`engine.index_topk`, the checkpoint's 512 as shipped, 2048 priced in the card) |
| [`cluster_deepseek-v4.1-flash-1214_mxfp4-fp8_w4.example.json`](../deploy/cluster_deepseek-v4.1-flash-1214_mxfp4-fp8_w4.example.json) | DeepSeek-V4.1-Flash-1214 on four nodes with six slots, a shared 1M-token pool and adaptive DSpark up to depth 4. [Prepare the checkpoint](model_cards/DeepSeek-V4.1-Flash-1214.md#prepare-the-checkpoint) before starting. |
| Avifenesh EXL3 2.8 bpw on [two](../deploy/cluster_deepseek-v4.1-flash-1214_exl3-2.8bpw_w2.example.json) or [four](../deploy/cluster_deepseek-v4.1-flash-1214_exl3-2.8bpw_w4.example.json) nodes | DeepSeek-V4.1-Flash-1214 with a shared 1M-token pool. Two nodes serve four slots at DSpark depth 0–7. Four nodes serve sixteen slots at depth 0–5. [Prepare the 1214 Engram source](model_cards/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw.md#prepare-the-checkpoint) before starting. |
| `cluster_mimo-v2.6-flash_mxfp4-fp8_w{4,2}.example.json` | MiMo-V2.6-Flash as shipped (MXFP4 experts, fp8 dense, the BF16 matrices in their 12-bit form), four nodes with a 128K BF16 K/V pool or two nodes with a 256K K/V pool in the fp8 row form (`kv_dtype`), four request slots, MTP depth 1 |
| `cluster_flint_fp8-nvfp4_w{1,2,4}.example.json` | Flint as shipped (the routed experts in the export's per-projection FP8 / NVFP4 formats, every BF16 matrix the GEMM interface serves in its 12-bit form), one, two or four nodes, a 512K BF16 K/V pool, eight request slots, no draft head (`mtp` off) |
| `cluster_inkling-2-mini_nvfp4-mxfp8_w{1,2,4}.example.json` | Inkling 2 Mini as shipped (NVFP4 and MXFP8 routed experts under the checkpoint's activation recipe, the BF16 decode matrices in their 12-bit form), one, two or four nodes, the same matrices kept in BF16 for verify passes of several requests (`"bf12+bf16"`), a BF16 K/V pool of 384K, 768K or 1.5M tokens with one plane per layer visit and per draft layer, eight request slots, the bundled draft model with a scheduled verify depth, image inputs |

One template per model, quant and world (2026-09-14): the modes a template
does not name are knobs — `--no-mtp` for the plain T=1 world, `--mtp-depth N`,
`--max-concurrency N`, `--kv-capacity N`, `--kv-dtype fp8`,
`--prefix-cache-gib X`, `--dense-weights checkpoint --fp8-head gemv`,
`--bf16-weights checkpoint` — appended with
`dgpp-cluster up --knobs "..."` (deploy/README.md lists the retired variants
and the knobs that reproduce them).

`bf16_weights` (every template sets it) keeps a lossless 12-bit form of the
BF16 matrices that decode streams: bit-identical results from 0.75 of those
bytes. `"bf12+bf16"` keeps both forms resident — about 0.75× those matrices in
additional memory (the startup memory plan lists it as "bf16 decode packing"),
prefill untouched. `"bf12"` keeps the 12-bit form alone: each matrix's BF16
bytes return to the node as its layer loads (the plan's weights line says
"packed bf16 matrices released", and the boot log's second `bf12:` line reports
what came back), the footprint drops BELOW the BF16-only one, and a prefill
GEMM expands what it reads into a small scratch ("bf16 prefill expansion
scratch") — about 10 ms per prefill chunk on four-node GLM-5.3-Flash, 20 on
two nodes. Use `"bf12"` where the context is bounded by the node's memory (the
two-node GLM-5.3-Flash and full GLM-5.3 templates do) and `"bf12+bf16"` where
there is room. It takes effect on GLM-5.3-Flash, GLM-4.7, the full GLM-5.3 and
Qwen3.8-Flash-Next's FP8 checkpoint (where both values keep both forms resident);
`--bf16-weights checkpoint` turns it off. Resident images are shared by all
three values: switching never rebuilds them.

`kv_dtype` affects GLM-5.3's latent cache, MiMo's and Flint's K/V caches and, on the
Qwen3.8-27B NVFP4 mixed release, the Qwen3.5 K/V cache (`fp8`: the
release's shipped per-layer `k_scale` / `v_scale`; `prefill_attention`
then picks the attention's arithmetic over it, bf16 or fp8). Qwen3.8-Flash-Next
also accepts bf16 or fp8 K/V with per-token, per-head scales.
GLM-4.7 K/V caches stay BF16. Qwen's `ngram_table` and `dense_weights` settings
control table residency and optional FP8 encoding of dense projections.
The Qwen NVFP4 templates, including YaRN, set `engine.fp8_head: "mma"`.
With `dense_weights: "fp8"`, this uses streaming MMA above the dense GEMV
threshold and within the configured decode capacity, including short prefills
in that interval. Matched one- and two-Spark teacher-forced checks passed.

The interface default remains `"gemv"` for configurations that omit the key.

The service rejects unsupported `fp8_head` values. MMA requires Qwen and FP8
dense weights.
The setting is distributed by rank 0 and included in the configuration digest,
so peers use the same dispatch. It changes floating-point accumulation order.
Use `--fp8-head gemv` to restore the previous head path. When restoring BF16
dense weights, pass `--dense-weights checkpoint --fp8-head gemv` together.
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

`engine.kv_capacity` is one shared token pool across request slots, not a
per-slot allocation multiplied by `engine.max_concurrency`. Four simultaneous
262,144-token requests need 1,048,576 tokens plus prefix-snapshot bookkeeping
space. The four-node Qwen FP8 template uses 1,052,672 tokens and four slots,
with a 40 GiB prefix arena. Each request's context includes both its prompt
and generated tokens. Full admission reserves that lifetime token budget;
unused prefix entries can be evicted to free pool blocks for new requests.

Use a separate config for each checkpoint. For example, a site-local
`deploy/cluster_glm-5.3-flash_nvfp4-fp8_w4.json` can select the composed
`HawkBearPig/GLM-5.3-Flash-NVFP4-FP8` checkpoint. Size its context and prefix
arena with `--memory-plan`; the smaller weight footprint does not imply
one fixed cache capacity for every deployment.

**The same hybrid on two nodes.** Each rank then holds 94.71 GiB of weights
instead of 50.74 GiB, which leaves about 12 GiB for the context once the
3 GiB headroom is reserved (a serving process holds 2.3 to 2.8 GiB beyond its plan, whatever the context or the load). At four request slots with MTP the draft block's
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

`http.max_body_bytes` caps each serialized HTTP request body. The default is
268435456 bytes (256 MiB), allowing large document prefills and conversation
histories with tool calls and JSON escaping. To allow up to 1 GiB, add this
top-level section to the deployment JSON:

```json
{
  "http": {
    "max_body_bytes": 1073741824
  }
}
```

Use a positive integer byte count. The binary flag
`--http-max-body-bytes 1073741824` overrides the file; the launcher accepts it
through `--knobs`. The startup log reports the effective byte limit. Changing
it requires restarting the server with the new configuration.

The limit does not allocate that much memory upfront. Upload buffers and JSON
parsing use host memory as requests arrive; larger simultaneous uploads can
therefore consume more host memory. Tokenized prompts and requested output
must still fit `engine.kv_capacity` under the configured admission policy.
There is no fixed conversion between serialized bytes and model tokens.

HTTP 413 means the request exceeded this byte limit before reaching the model;
the response names `http.max_body_bytes` and its value. Some agent clients,
including OpenCode, respond to 413 by compacting their conversation, which can
look like a much smaller context window. Adjust the byte cap for that case;
increasing the KV pool alone does not change it.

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

For prefix caching, size the snapshot arena and KV pool separately. Startup
and `--memory-plan` report snapshot slots, bytes per slot and actual arena
allocation. The [prefix-cache guide](prefix-cache.md) lists the current recipe
capacities and explains when a larger `prefix_cache_gib` helps. With
`nvme_cache.enabled`, the entries the arena evicts are kept on each node's
NVMe instead of being lost, as [the cold tier](nvme-cache.md) describes and
[its subsection below](#the-nvme-cold-tier) operates.

Reserve enough node memory for weights, model state and runtime buffers.
The GLM-5.3-FP8 main stack alone uses about 82 GiB per rank at TP=4;
other checkpoints have different footprints. The serving applications
check their allocations before loading:

- before anything is allocated, every rank computes its **memory plan** —
  the resident weights, the KV cache pool, the draft block's per-position
  hidden cache, every activation and scratch buffer, the prefix cache
  arena and the engine's own buffers, from the same formulas the
  constructors use — logs it itemized, and refuses to boot (exit 1, the
  world never forms) when the plan and the driver's page records (1.35 %
  of the plan) exceed the node's available memory (the kernel's
  `MemAvailable`). The check keeps no margin and logs what the plan
  leaves. `engine.memory_headroom_gib` sets memory aside for whatever else
  the node runs. The refusal names the largest items and the largest
  `kv_capacity` the node would hold as configured. `dgpp-serve --config
  /path/to/cluster.resolved.json --rank R --memory-plan` runs the check alone and
  exits 0 or 1. A standalone run reads more available memory than a boot
  does, because a booting rank has its bus buffers and libraries up before
  it plans. The difference grows with the width of the model's bus slots
  and is 1.7 GiB on Ergo. Leave that much slack when sizing `kv_capacity` from
  one, or read the ceiling out of a refusal.
- the loader's own check that the resident footprint, its staging mirror
  and the driver's page records for both fit the node's available memory
  remains as the second line and fails immediately with a clear message —
  never three minutes into a load.
- the loader reads each source tensor exactly once (prefetch, copy, drop),
  keeping the checkpoint page cache bounded during loading; the checkpoint's
  mmaps are released the
  moment the last layer is on the device (`GlmLayerStream::release_sources`).
- the process *tries* to lock its memory (`mlockall` with `MCL_CURRENT |
  MCL_ONFAULT`, before the model is constructed) as a safety net against
  swap-in faults in the decode loop. A page is locked once it is touched,
  so the unused text of the CUDA libraries stays on disk. This is optional: with the one-pass loader a rank with the
  pin off measured identically (p99 46 ms, 0 stalls, no swap traffic over
  1000 steps). A finite `RLIMIT_MEMLOCK` is logged, not warned about;
  `DGPP_MLOCK=off` skips the attempt. RDMA registration still requires a
  sufficient memlock limit with this optional pin disabled.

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

**Budgeted prefill** (`engine.prefill_budget_tokens`, `--prefill-budget-tokens`)
is shared by the eager and graph engines for every serving model family.
Qwen4Exp and GLM-5.3-Flash also retain their resumable image paths.
The default, -1, starts with 256 reader tokens before measuring any workload.
It rounds down to the engine's alignment, allowing at least one aligned chunk,
and caps the result by the engine's work limit and any explicit idle budget.
For engines that advance grouped readers, the automatic idle budget starts at
4,096 tokens, with the same capacity and alignment rules. These are shared
starting values independent of model and quantization. The serving policy
adapts automatic budgets to measured pass duration, using the idle value as
its ceiling. Explicit token budgets remain limits. A 2,048-token engine therefore
starts at 256 with a 2,048-token ceiling; a 4,096-token engine has a 4,096-token ceiling.
Larger explicit busy budgets amortize weight streaming and conversion across
more tokens but can increase the pause between decode steps.
The budget counts reader tokens. Decoder rows share remaining scratch;
reader chunks shrink only when the combined rows exceed physical capacity.
On the mixed-prefill families (every serving executor; see
[shared execution](continuous-batching.md#current-shared-execution-and-policy))
the busy budget, and the adaptive limit, is one amount per pass shared by
every prompt reading in it: four prompts beside decoders under a 1,024-token
budget get 256 tokens each per pass. Size it for the readers together, not
per prompt; executors without a shared walk keep a per-reader limit.
An explicit zero preserves full-prompt admission within a scheduler pass;
model and snapshot boundaries still split the work. Qwen retains its internal
4,096-token limit and reports token progress after each completed chunk.
Both budgets are cluster-level configuration under `engine`, with CLI overrides:

```json
{
  "engine": {
    "prefill_budget_tokens": -1,
    "prefill_idle_budget_tokens": 4096,
    "decode_gap_target_ms": 1000,
    "first_token_target_ms": 3000
  }
}
```

Use an idle value within the selected engine's capacity (for example 2048 for
a 2K engine), or omit both fields to select the automatic values. Explicit
positive busy/idle values are validated, not silently rounded. A deployment can override
them at its next start with
`--knobs "--prefill-budget-tokens 256 --prefill-idle-budget-tokens 4096"`.
The startup line names the resolved budgets and the sizing policy —
`adaptive: decode-gap target 1000 ms, first-token target 3000 ms` or
`fixed budgets (both latency targets 0)` — and the values are reported in
service admission metrics and carried in rank 0's warm record to every worker. Changing the
cluster configuration requires a restart. Existing explicit settings retain
their values.

The latency targets default to 1,000 ms between token-producing decode passes
and 3,000 ms from request arrival to its first token, including queueing. Set
`engine.decode_gap_target_ms` and `engine.first_token_target_ms`, or their CLI
forms `--decode-gap-target-ms` and `--first-token-target-ms`, in the range
0–3,600,000 ms. Zero disables that objective; both zero retain fixed busy/idle
budgeting. These are targets, not hard deadlines: a running GPU operation,
engine alignment, a long prompt, occupied slots or KV pressure can make them
unattainable. A decode pass may deliver several speculative tokens.
The decode-gap default is the measured knee on the four-node
Qwen3.8-Flash-Next FP8 example: 1,000 ms kept mixed and sustained elapsed
within 1 % of a 3,000 ms target while cutting an incumbent decoder's worst
pause from 1.8 s to 0.5 s and halving an arrival's first-token wait; 500 ms
cost about 4 % of sustained throughput and 300 ms about 8 %, each delaying
the long prompt's own first token further. Tighter targets produce more
frequent decode opportunities but lower prefill throughput by repeating weight
streaming and launch work over smaller chunks; a looser decode-gap target
(up to the 3,000 ms first-token target) favors long mixed workloads at the
cost of longer pauses for whoever is decoding. Choose by the service's
latency tolerance.

Additional controller settings use the same names under `engine` and hyphenated
CLI flags:

| Setting | Default | Range | Effect |
| --- | ---: | ---: | --- |
| `prefill_latency_headroom_pct` | 15 | 0–50 | Reserve a fraction of the latency target for variation. |
| `prefill_growth_factor` | 2 | 2–4 | Bound upward work probes relative to the last representative observation. |
| `prefill_cost_recovery_pct` | 25 | 1–100 | Weight a cheaper observation when recovering from a high cost estimate. |
| `prefill_initial_tokens` | 256 | 1–1,073,741,824 | Start automatic budgeting here before measuring work; adjust to engine alignment, capacity and the idle ceiling. |
| `prefill_idle_floor_tokens` | 1024 | 0–1,073,741,824 | Smallest quantum while nothing decodes and nothing waits for a free slot: a lone reader never shrinks below it once its cost is measured, an arrival during its chunk waits at most that chunk. 0 floors at the alignment. |

Slowdowns always update the estimate immediately. Lower recovery weight or more
headroom favors stability; faster growth explores throughput headroom sooner.
These settings do not relax token limits or engine geometry. Existing shared
controls remain `max_concurrency` (default 8), `queue_limit` (64) and
`admission_gather_ms` (3 ms, only while idle). Deployment templates may override
them. Raising queue capacity can increase first-token waits; it does not create
GPU capacity. Fair reader allocation remains mandatory rather than a tuning
switch; overload can still delay a request that cannot obtain a slot or KV.

Tune concurrency and KV capacity to the deployment first, then choose latency
targets and a prefill ceiling. Keep the gathering window short for interactive
traffic; increasing it only helps when idle arrivals can form a useful batch.
Use the queue limit to bound accepted backlog. The `admission` setting defaults
to `full`, reserving the prompt and maximum completion before starting. The
optional `grow` policy uses `admission_window` (256 tokens by default) to grow
reservations. Growth first evicts least-recently-used unattached prefix-cache
entries until the next step fits, checking actual free blocks after each release
because entries can share blocks. If only the minimum growth fits, it keeps that
smaller reservation instead of evicting more cache for a full window. Attached
entries remain protected. Once no evictable entries remain, genuine exhaustion
may still end the youngest live request with `finish_reason: length`. It is a memory
admission tradeoff, not a substitute for a latency target. Adjust the controller
headroom, growth and recovery only after observing throughput and target misses.
Agent clients ask for a large output per call — opencode 32,767 tokens — and
full admission reserves the prompt plus all of it for every live request:
five sessions hold about 160K tokens of reservations their answers never use,
and a four-slot 397K-token pool evicted idle sessions' prefixes at four to six
agents in a field deployment (one Spark, Qwen3.8-Flash-Next NVFP4, 2026-10-21).
Doubling the pool's tokens with `kv_dtype: "fp8"` removed nearly all of those
losses there (103/105 and 105/105 on that operator's answer check, 100K needle
retrieval intact). That operator also read idle prefill 4–11 % slower and
per-call decode 6–11 % slower beside 0–2 other requests. Measured here on the
one-node Flash-Next NVFP4 template (2026-10-22, two boots per mode, 6K–104K
cold prompts, 256 output tokens): decode is the same pass either way, 39.3–40.4
ms bf16 against 39.5–40.6 ms fp8 at every context, since the sparse decode
attention reads only the selected tokens; prefill is 14–20 % slower on the
fp8 pool (0.54–0.64 → 0.65–0.73 ms a token), the default bf16 arithmetic
widening every code before the math. `engine.prefill_attention: "fp8"` is the
lever against that where the family supports it (measured on the 27B: 352 →
320 s at 262K; not yet measured on Flash-Next). On the 27B's dense attention
the fp8 pool decodes faster at long context (256K: 212 → 156 ms/pass). `admission:
"grow"` or a smaller client output cap are the alternatives.

The shared controller learns completed-pass cost separately for decoder-load
ranges, including the prefill, decode and snapshot work before the next yield.
Since 2026-10-22 it also learns the decoders' own pass, from ticks that only
step, per decoder-load range, and charges a chunk only for what it adds to
that pass: the target less the decoders' pass is the room for tokens, and
`scheduler.prefill_chunks.decode_pass_ms` (`dgpp_prefill_decode_pass_ms`)
shows the pass it takes out at the last tick's load. Before that it charged
the whole pass to the chunk, so a small chunk looked dear per token and the
limit it produced made the next one dearer still: with decoders live, every
quantum whose pass ran between 42.5 % and 85 % of the target was an absorbing
state (growth is bounded at twice the last quantum, and a quantum grows only
when its pass is under half the allowance), and one slow pass walked the limit
down the ladder for good. A field deployment with five coding agents on one
Spark read the limit at 128 tokens, 32 per reader, for whole runs.
By default, the first unmeasured workload starts at 256 tokens, bounded by the
busy budget and engine geometry. `prefill_initial_tokens` changes this starting
point while retaining automatic growth. A new decoder-load range borrows the most conservative measured
rate, then learns its own estimate without changing the other ranges.
With default tuning, work grows by at most twice an
observed quantum and uses a small set of aligned sizes, with latency headroom;
slowdowns reduce the next limit immediately. Short final tails do not distort
the estimate, including groups whose allocation was trimmed to their final tails.
Completed groups do not calibrate the next bulk read-in: their final projections
and admission costs differ from an unfinished reader's next chunk.
Uninterrupted readers and a fresh reader on an idle engine use the full
first-token time allowance. When an arrival is queued during an ongoing
prefill and can obtain a slot, the next quantum uses half that allowance,
reserving half for time already spent waiting for a yield. It does not predict
when a request blocked on slots or KV can start. Existing fair reader shares
and at least one aligned chunk preserve progress. Rank 0 journals each
selected limit; workers never schedule from their local clocks.

JSON `service.latency_target_misses` counts `first_token` and `decode_gap`
misses. Prometheus exposes `dgpp_first_token_target_misses_total` and
`dgpp_decode_gap_target_misses_total`. The selected ceiling appears as
`scheduler.prefill_chunks.adaptive_limit_tokens` and
`dgpp_prefill_adaptive_limit_tokens` (zero with fixed budgets), with a
corresponding rank gauge. Compare throughput and latency distributions as well
as these counts when choosing targets for the deployment.

For budget tuning, JSON metrics expose `scheduler.prefill_chunks`: physical
advance `steps`, offered reader `budget_tokens`, `available_tokens` capped by
each reader's remaining prompt, and actual `computed_tokens`. Compare counter
deltas over the workload. Computed/available measures how much offered work
was executed after removing unused final-tail capacity; snapshot boundaries,
alignment and shared scratch can still reduce it. Computed/budget also includes
capacity left over when prompts finish. These counters cover budgeted advances
only, count a grouped walk once, and exclude decoder rows and monolithic
prefills. Prometheus exposes the same counters as
`dgpp_prefill_chunk_{steps,budget_tokens,available_tokens,computed_tokens}_total`,
with corresponding `dgpp_rank_prefill_chunk_*` counters on each rank. High token
utilization alone does not establish good throughput or acceptable decode gaps.

All deployment examples inherit automatic budgets and the shared latency
policy. Their native capacities retain a 2,048-token ceiling for GLM/MiMo and
4,096 for Qwen/DeepSeek without model-specific scheduler settings. Existing
local files may still carry positive busy/idle overrides; those remain caps
until removed or changed. See [deployment defaults](../deploy/README.md#shared-scheduler-defaults).
A positive explicit budget bounds aligned prefill work before each decode pass.
Engines with mixed prefill/decode execution enable early text admission by default. Queued text shares
bounded prefill work, and decoder verification shares projections with an
unfinished reader. With fixed budgeting, decoders that preceded a reader retain
the busy-budget interruption bound, while decoders admitted during its prefill
may share larger idle-budget chunks. Adaptive budgeting applies the decode-gap
target to both groups. Slot and KV reservation limits still apply.
`engine.prefill_early_admission=false` (`--no-prefill-early-admission`) restores
the former leftover-only admission. Automatic admission resolves from engine
capabilities after construction; it does not inspect model or drafter names.
All serving layer executors implement the mixed-row contract, including the
Qwen35 executor with DFlash. The adapter checks each batch's row capacity,
context and continuation workspace before mixing it. Image readers retain
their existing separate execution paths.
The budget must be a multiple of the snapshot alignment and fit prefill scratch.
Smaller chunks trade prefill throughput and TTFT for shorter pauses in
other streams. Request reservations are held before the first yield, and
cancellation releases the unfinished slot and its prefix references.

`engine.prefill_idle_budget_tokens` (`--prefill-idle-budget-tokens`) optionally
uses larger chunks when no request is actively decoding. It must be at least
the enabled busy budget, use the same alignment and fit the prefill scratch
limit. Zero uses the busy value as the ceiling when the busy budget is explicit;
with automatic busy budgeting, grouped prefill resolves it as described above.
The scheduler checks for active
decode after cancellations and before each chunk, so a long prompt can speed
up after its decoding peer retires. Required snapshot and structural cuts still
split chunks. Executors whose state permits arbitrary aligned cuts fill each
work budget from the cursor position; fixed-grid executors preserve their
required boundaries. Short cold prompts can group up
to the selected budget.
Larger idle chunks also increase the maximum wait for cancellation or a newly
arriving request; they do not preempt a chunk already running.

Shared execution reduces the extra model walks caused by early admission,
but does not guarantee identical throughput for every workload. A long
prefill still holds a slot while newly admitted requests decode, and required
cuts, padded decode rows and batch shapes affect how much work fits each
walk. For MoE models, which tokens decode together also changes reuse of
expert weights; repeated identical answers can favor synchronized batches. Compare fixed-work mixed loads with
`scripts/serve_admission_bench.py`; isolated token rates alone do not measure
this cost. Include both the previous executable and the same executable with
early admission disabled when evaluating a deployment.

`engine.prefix_min_tokens` (`--prefix-min-tokens`, default 1024) is the prefix
cache's entry floor. A cold prefill cuts at a prompt's structural boundaries
only where a snapshot can stand — the cache on and the boundary at or past
the floor. Prompts below the floor avoid those structural prefix cuts;
the prefill budget can still split them across GPU advances. No snapshot
of any kind — prefill cut, head or body cut,
rolling or close entry — is taken below that position. A shorter prompt still
attaches to a matching entry; it just never takes a slot, so a stream of
health probes or tiny side requests cannot push a long conversation's entries
out of the arena. `engine.prefix_head_snapshots` (`--prefix-head-snapshots`,
`--no-prefix-head-snapshots`, default on) keeps one more entry per cold
prefill at the prompt's first structural boundary past its start (a long
system prompt's end), where the next conversation under that prompt or the
turn after a client-side compaction attaches. Both are world settings pushed
to every peer; `/v1/metrics` shows them under `prefix_cache` as `min_tokens`
and `head_cuts`, with `head_snapshots` counting the head entries taken.
`engine.prefix_partial_hits` (`--prefix-partial-hits`,
`--no-prefix-partial-hits`, default on) lets a prompt that differs from every
entry before a stored position open on the tokens it shares with the nearest
one, on model families whose cached state is the KV rows alone. `/v1/metrics`
counts those admissions as `partial_hits`. `engine.prefix_tail_snapshots`
(`--prefix-tail-snapshots`, `--no-prefix-tail-snapshots`, default on) keeps a
finished answer's entry at its last token when the answer ended partway
through a multi-token step, on families that can save a request's state
behind its position. `/v1/metrics` counts those as `tail_snapshots`.
`engine.model_call_text` (`--model-call-text`, `--no-model-call-text`, default
on) writes a tool call from the history as the model wrote it when the client
returns the same arguments in another spelling, on models whose template
writes argument text as given. See [the sizing guide](prefix-cache.md).

Unfinished prefills share the selected budget in deterministic arrival order,
with rotation when the budget cannot cover them all. Short prompts can
prefill together when a group admission fits the budget. Snapshots from an
unfinished prefill remain private until completion. The settings and warm
journal records carry both budgets; every rank follows the same token cuts.
`/v1/metrics` reports `prefilling`, `prefill_ms` (execution counted once),
and `prefill_request_ms` (summed request waits, including waits between
chunks). Logical and computed prompt-token counters advance with each chunk,
including cancelled partial work; their difference counts attached cache
tokens.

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

**The MTP draft experts** (`engine.mtp_expert_format`, `--mtp-expert-format`):
`fp8` serves a natively-FP8 draft (Qwen3.8-Flash-Next); `bf16_fused` decodes
the RadixArk fused BF16 draft to FP8 at load. Qwen3.5-122B-A10B's draft ships
per-expert BF16: `bf16` encodes each draft expert to block FP8 at load (other
families refuse it; the dense 27B draft serves its BF16 MLP as shipped).
Draft-only loss in all encoded forms — the verify reads the exact target —
so greedy transcripts match the plain world; measure acceptance before
quoting it. Qwen3.5-122B-A10B templates select depth 2; throughput and
acceptance measurements for the shipped templates remain pending under
[the benchmark protocol](benchmarks.md#workload-and-timing).

**The draft depth** (`engine.mtp_depth`, `--mtp-depth`, 1–5 for MTP chains,
7 for MiniMax DSpark, with `mtp`)
is the number of draft tokens verified per decode step. Depth 1 is the
two-row step: the pending token and one draft through the main stack, the
draft block proposing the next draft. A deeper step feeds 1 + depth rows,
and the block proposes the later drafts by running one more row per draft
on its own output (the single block's recursion — its hidden for the row
after the last accepted one is its own previous output, not the main
stack's; the KV and hidden it writes past the counter are provisional and
the next real rows overwrite them). The verdict, the commit and the
rollback are the same machinery over T rows; the sampled verdict tests
the drafts in order (a stand moves to the next row, a reject ends the
step on the residual token, the last row reached is sampled plainly) and
a host fallback continues the chain exactly as the device would have.

Qwen graph serving supports `engine.max_concurrency: 16` with MTP enabled and `engine.mtp_depth: 3`, using up to 64 verification rows. Reserve sufficient KV and graph memory; the shipped recipes remain unchanged. Validate on idle hardware before deploying a new build to all ranks. Keep `engine.mtp_schedule: false` for C16/MTP3. Its sixteen slots and seven batch families use 46 graph variants per verification depth; scheduling needs at least two depths (92 variants), exceeding the limit of 64. Enabling it fails startup with the conflicting settings and a remedy: disable scheduling to retain C16/MTP3, or reduce concurrency.

Qwen's 17-64-token decode walks use kernel-only BF16 lowering,
including the BF16 sites retained by `dense_weights: "fp8"`. This avoids
cuBLASLt memset nodes at real tensor-parallel shard shapes. Decode walks
of at most 16 tokens and prefill retain their existing dispatch, including
MTP hidden projections with multiple matrix rows per token.

The 8- and 12-slot graph families are shared across models. Configurations
above eight slots may capture more variants and choose smaller padded batches.
Those variants also reduce the scheduling budget: DeepSeek at 11 slots and
depth 2 now needs 34 variants per depth, so two depths no longer fit the
64-variant limit. The shipped recipes stay at or below eight slots and retain
their existing families.

**The scheduled verify depth** (`engine.mtp_schedule`, `--mtp-schedule`;
needs `decode_graph`, `mtp` and a depth of at least 2 to matter) lets a
greedy request verify fewer rows than the whole draft block on a step
whose drafts are unlikely to stand. The confidence is DeepSeek-V4.1's
DSpark confidence head where there is one; every other MTP family
(GLM-5.3-Flash, Qwen3.8-Flash-Next, GLM-4.7, the full GLM-5.3) takes the
draft head's own probability of each draft from the device sampler (the
draft picks report logprobs; the draft token itself is unchanged), so it
needs `sampling_candidates` > 0. The head emits a per-position acceptance logit; the engine
verifies the leading drafts whose prefix-survival probability beats the
value of one verify row, `lambda × row_ms`, and stops at the first that
falls below (the survival is monotone, so the verified drafts are a
prefix). A draft not verified is decoded plainly next step, so the
committed transcript is the plain greedy one at every depth — the change
is the step's cost only. Each depth replays its own captured variant (the
bus's 64 graph variants bound them: two per slot per depth plus two per
batch family; a spread of depths that always keeps the full block is used
when the budget is short, and a policy depth rounds up to the next
variant). The batched replay takes one depth for its slots, the deepest
any of them asks for; a sampled request, and a batch holding one, verify
the whole block. The constants are the world's (every rank takes rank 0's, so every
rank derives the same depth from the replicated confidence):
`mtp_schedule_row_ms` (`--mtp-schedule-row-ms`, one verify row, default
8), `mtp_schedule_base_ms` (`--mtp-schedule-base-ms`, the step's fixed
cost with the draft, default 28), `mtp_schedule_lambda`
(`--mtp-schedule-lambda`, the value of decode time in tokens/ms; 0, the
default, is the reservation rate `1 / (base + row)` — a verify row is
taken only when it beats a plain step's rate), `mtp_schedule_min_depth`
(`--mtp-schedule-min-depth`, the fewest drafts a step verifies, default
1), `mtp_schedule_max_live` (`--mtp-schedule-max-live`, default 0: past
that many live requests a step verifies and drafts the minimum depth
only, the pass a fixed depth of the minimum runs). The scheduled path gives up the pipelined replay's launch-ahead (the
graph to launch is not known until the previous replay's confidence is
published at its tail), so a stream that stays at the full block pays the
graph launch (~0.5 ms a step) for nothing; the win is on the streams the
policy shortens. Measured on four nodes (2026-09-14, greedy): every class
faster — chat 33.4 → 24.6, prose 27.4 → 22.7, code 21.9 → 18.9, json 21.9 →
19.1, math 21.8 → 19.8 ms/token at `mtp_schedule_lambda` 0.045 (the
achieved throughput, the optimum; the reservation-rate default is 2–4 %
behind), transcripts identical; at two live requests prose 34 → 51 and chat
37 → 54 tok/s aggregate. On the families without a confidence head at
`mtp_depth` 2 (GLM-4.7, GLM-5.3-Flash) it is exact and throughput-neutral:
one row is at stake per step, so leave it off there unless a deeper draft
is served. Set `mtp_schedule_row_ms` to the family's measured extra row
(DeepSeek 8, GLM-5.3-Flash 12, GLM-4.7 3 ms) and `mtp_schedule_lambda` to
its achieved tokens per millisecond. The engine logs the replays per depth
at shutdown.
Measured on the fabric (2026-09-06, one greedy request, 300 tokens): the
step is 31.5 ms plain, 42–43 ms at depth 1, 54–56 ms at depth 2 — each
verify row is its own expert bytes (~10 ms), the chained block row
~2.5 ms — and the second draft stood 45 % of the time on prose, 56 % on
JSON, 65 % on code (the first: 78–87 %), for 2.21 / 2.41 / 2.51 tokens
per step against 1.80 / 1.81 / 1.88 at depth 1. So depth 2 is 41.7 vs
43.5 tok/s on prose (−4 %), 44.7 vs 43.1 on JSON and 46.5 vs 44.7 on
code (+4 %), and −4 % on an 8K-context summary; it pays when p1·p2
exceeds ~0.28·(1 + p1), about p2 > 0.63 at p1 0.8. Depth 1 stays the
default; the stats line's per-position acceptance says what a workload
would get. On GLM-5.3-Flash and Qwen3.8-Flash-Next every step past depth
1 is a scalar replay (their row batches carry the two-row step only), so
`max_concurrency` above one serves requests round-robin per step; GLM-4.7
batches depth 2 (the decode rows are the recipe's shape, `serve: decode
rows 12 (4 slot(s) x 3 row(s) ...)` in the boot log) but loses to depth 1
under concurrency there — each 4-row GEMV chunk re-reads its BF16 attention
projections (docs/measurements.md) — so its recipe keeps depth 1.
Changing the depth changes the config digest; the transcript does not
change (a greedy request decodes the plain transcript at any depth, a
sampled one the same distribution — the loopback gates pin both).

**The KV cache's dtype** (`engine.kv_dtype`, `--kv-dtype`) chooses the
latent cache's storage format: `bf16` keeps the rows as the projection
left them (every parity gate's format); `fp8` stores e4m3 codes with one
fp32 scale per row (~2^-4 relative error per element); `fp4` stores e2m1
codes in blocks of 16 with an e4m3 scale per block over the row scale
(~2^-2 per element). The attention kernels dequantize a tile into bf16
shared memory as they gather it, so everything past the load is the bf16
kernel; the index cache, the tail rings and the selection are unchanged in
every format, so a quantized cache changes the attention values, never
which tokens are attended. On the Qwen3.5 family `fp8` is the mixed NVFP4
release's own `kv_cache_scheme`: the Full layers' planes hold e4m3 codes of
K / k_scale and V / v_scale (the per-layer BF16 scalars the release ships,
widened to f32 in the layer image), the appends divide and round once,
and the attention kernels widen a tile's codes to bf16 in shared memory
(exact) with k_scale folded into the softmax scale and v_scale on the
output — the bf16 kernels' bits on those widened planes. `engine.prefill_attention: "fp8"`
keeps that pool and runs the prefill attention on the fp8 tensor cores:
Q quantized per row to e4m3 (its scale folded into the softmax multiplier
with k_scale), the probabilities rounded to e4m3 against the row's running
maximum, both products on the e4m3 mma — the faster long prefill for a
further deviation the model card measures; decode rows keep the exact
widened walk under either value, and the key needs the fp8 pool. The DFlash2
drafter's planes stay bf16; the fp8 pool is refused with `engine.mtp` (the MTP
draft layer ships no scales) and on releases without the scheme. Decode
rows grouped by request (the drafter's verify blocks, a batch's spans)
take the block form in either format: every K/V tile staged once per
group instead of once per row, the row form's bits. The format is part of
the world's settings (the head pushes it, the config digest carries it)
and every rank runs the same
one. The quantized formats are a memory trade an operator makes
deliberately: at 262k tokens they save 1.5 GiB (fp8) or 2.2 GiB (fp4) per
rank against a 98 GiB plan, and the model's answers change with them. The
Qwen3.8-Flash-Next K/V cache takes `bf16` or `fp8` (e4m3 rows with one scale
per (slot, kv-head); BF16 attention dequantizes in-kernel and the pool is
~1.86x smaller); `fp4` is not implemented for Qwen. Native
FP8 QK/PV products are independently available through
`engine.prefill_attention: "fp8"` and `engine.decode_attention: "fp8"`, both
requiring `engine.kv_dtype: "fp8"`. Defaults retain BF16 compute. See
[the recipe and validation](qwen_fp8_kv_plan.md) before selecting a deployment mode.

**The DeepSeek-V4.1 prefill mode** (`engine.prefill`, `--prefill
bounded|exact`, default `bounded`) applies to the `deepseek_v41` family
only. `bounded` is the model's own serving recipe (its tech report's
"Decoder SWA Bounded Replay"): the twenty encoder layers run over every
prompt row, layer 20's compressor and index keys are published for every
row (the decoder's global KV), and the twenty decoder layers run over the
prompt's last 128 rows only, their window floored at that segment's start
— about half the prefill work of the exact walk. Across the chunks of one
prefill call the encoder output of the last 128 rows carries over to the
last chunk; a prefix-cache snapshot position closes such a span so the
saved state is complete, and a resumed prefill's segment sees the rows
before it through the ring. `exact` runs all forty layers over every row
(every parity gate's mode; `docs/deepseek_v41_flash_plan.md` §1.8 and the
G5 record). The mode is part of the world's settings (the head pushes it,
the config digest carries it); decode is the same in both.

**The DeepSeek-V4.1 index budget** (`engine.index_topk`,
`engine.candidate_topk_blocks`, `engine.candidate_block_size`; 0 = the
checkpoint's, which is 512 entries per query out of a 2048 × 8 candidate
pool) replaces the indexer's selection width for the `deepseek_v41` family
alone: every compressing layer's attention reads exactly the entries the
budget names, so a wider budget shows each query more of its context (the
lever against the sparse attention's misses on long inputs) and changes the
model's answers, not only its speed. The select networks serve up to 2048.
The budget is part of the world's settings (the head pushes it, the config
digest carries it); a key on any other family is refused at boot. The
DeepSeek-V4.1-Flash-1017 template carries the key at the checkpoint's 512:
measured at 2048 on 2026-10-18 on the same binary (the
[card](model_cards/DeepSeek-V4.1-Flash-1017.md) has both budgets),
short-context decode was level, cold prefill ran 9 % (2K) to 48 % (32K)
longer and decode at 32K–512K of context 3–8 % slower per pass. The keys'
documentation is in [configuration](configuration.md#deepseek-v41-index-budget).

**The opt-in prefill levers** (`engine.prefill_bf16_partials`,
`engine.prefill_fold_scales`, `engine.prefill_fp8_gemm`,
`engine.prefill_fp8_experts`; `--prefill-bf16-partials`,
`--prefill-fold-scales`, `--prefill-fp8-gemm`, `--prefill-fp8-experts`;
each default off) trade the
prefill's exact arithmetic for speed within the quantized model's tolerance
— none is bitwise the default chain, so a deployment that turns one on can
serve transcripts that differ from the default's; the benchmarks list a
template's default-chain and levers-on numbers as separate rows. They apply to the Qwen3.8 AutoRound hybrid's packed
expert chain (the first two) and to any Qwen dense stack served under
`engine.dense_weights: "fp8"` (the third; refused without it). `prefill_bf16_partials`
writes the expert chain's down projection in bf16 and sums the per-expert
partials from bf16 (half the bytes a 4,096-token chunk writes and reads
back). `prefill_fold_scales` runs the wide packed expert GEMM with each
group's scale folded into the bf16 weight values and one fp32 accumulator
across K (Marlin's form). `prefill_fp8_gemm` runs the prefill-shaped dense
projections on the fp8 tensor cores from per-token 1 x 128 e4m3 activations
and the checkpoint's 128 x 128 weight scales (the reference stack's
blockwise GEMM) instead of dequantizing each matrix to bf16 for cuBLASLt;
its activation scratch is in the memory plan. Every rank runs the same
setting (the config digest carries them). Measured on the AutoRound hybrid
(docs/qwen38_autoround_int4_plan.md §6.15): the bf16 partials −3 to −7 %
cold prefill, the fp8 GEMM 0 to −3 %, the fold no gain (+3 % at 32K); the
first two together −3 to −6 % with HumanEval / GSM8K / extraction inside the
default chain's band, which is why the AutoRound template turns those two
on and no template turns on the fold. `prefill_fp8_experts` is the Qwen4
family's routed-expert setting, and the other families refuse it by name.
It re-encodes the block-FP8 experts at load to power-of-two scales and runs
the prefill's routed multiplies on the block-scaled tensor cores. Decode
reads the re-encoded weights as well, so it is the one setting of this
group that also changes decode. No template turns it on. The config digest
names each of these settings when it is on, so a persistent NVMe cache
written under one of them is not adopted without it.

**The expert GEMM's form and companions** (`engine.expert_gemm`,
`engine.expert_gemm_prefetch`, `engine.expert_tile_list`,
`engine.expert_gemm_pair`; `engine.ngram_prestage` for Qwen) are deployment
keys too, all bitwise the default chain and all at their measured best by
default (`wide`, 3, on, off, on). They exist so an A/B can pin a form from a
config file; nothing in the engine reads an environment variable to choose
a kernel.

Nothing else on the node needs setting. In particular a locked GPU clock
(`nvidia-smi -lgc`) is **not** required: the governor sits at 2400-2560 MHz
throughout decode on its own and the measured step distribution is the same
locked or unlocked. NTP between nodes only matters for reading logs side by
side, and `scripts/fabric_run.sh --node-probe` records each node's clock
offset per run so even that works without it.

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
  side requests from a client that changed its prompt. The decisions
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
