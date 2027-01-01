# Benchmarks

Serving throughput, decode modes and context scaling on the GB10 cluster. Each row identifies a model, weight format, node count and deployment configuration.

Every row was measured at the source revision and with the settings its
table names. The serving defaults changed on 2026-10-12: the prefill chunk
now grows to fit the latency targets instead of staying at a fixed token
budget, and `compact_batches` is on (see
[deployment defaults](../deploy/README.md#shared-scheduler-defaults)). The
older rows with fixed prefill budgets retain their original settings.
The measurements behind the scheduler change are in
[PR #112](https://github.com/HawkBearPig/dgpp/pull/112). When defaults
change again, keep each row's recorded configuration with its numbers.

The [short prefill table](#cold-prefill-at-512-tokens) covers 38 configurations.
Both four-node [NemoChonk Flash templates](model_cards/NemoChonk-Flash-422B-A24B-Preview.md#four-node-performance) use the January 1, 2027 campaigns at `be32b1578389`.
The four-node [Ling 3.3 Flash](model_cards/Ling-3.3-flash.md) DSpark results use the December 29 campaign at `92db2915c09d`.
The three [GLM-5.4](glm54.md) deployments use the December 28 build at `3cf98c318ba0`.
The four-node Hy4.1-flash results use the December 26 build at `12f9d43f9365`.
All three NemoChonk Nano deployments use the December 21 source tree `65455e353703`.
Both Qwen4-35B-A3B deployments use the 2026-12-21 results at `2b086d740187`.
The two Avifenesh 1214 deployments use the 2026-12-20 results at `a83eed38a513`.
Muse Glimmer uses the 2026-12-19 results at `0277e24d1a9a`.
Ergo v2 uses the December 18 performance results at `bf6d5b72cca5`.
The other 20 deployments use the December 17–18 results at `21bfd49b998c`.
Earlier entries identify the sources for unchanged rows, historical
comparisons and quality results.

| Measurement set | Date (UTC) | Source revision | Scope |
|---|---|---|---|
| NemoChonk Flash Preview MXFP4/BF16 | 2027-01-01 | `be32b1578389` (server `1d1da2af2ad1`, binary `dd4e1e016ee60bff`) | Four nodes, standard 06:56–07:29 UTC and fast 06:23–06:56 UTC. Each campaign covered C1/C2/C4/C8, twelve cold probes, context through 512K, 564 quality items, API checks, isolation and a plain transcript comparison. |
| Ling 3.3 Flash NVFP4 | 2026-12-29 | `92db2915c09d` (server `8174363b4d2e`, binary `ccf157e41bed7b8c`) | Four nodes, 17:28–18:47 UTC. Adaptive DSpark at C1/C2/C4/C8, twelve cold prefill probes, context through 512K, 564 quality items, API and transcript checks, and a fixed-depth DSpark comparison at C1. |
| GLM-5.4 EXL3 | 2026-12-28 | `3cf98c318ba0` (binary `8b4eb7394a80896d`) | Three four-node deployments, five classes at C1/C2/C4/C8, twelve cold probes per deployment, context through 64K, API, transcripts and isolation. Both DFlash2 runs also checked plain decode. All five launches had matching operation streams and zero swap on all ranks. No task-quality evaluation. |
| Hy4.1-flash BF12 | 2026-12-26 | `12f9d43f9365` (binary `fa28a36c383e3a23`) | Four nodes, one adaptive DFly2.1 campaign. Five classes at C1/C2/C4/C8, twelve cold probes, context through 256K, quality, API and transcript checks. |
| NemoChonk Nano Preview MXFP4/MXFP8 | 2026-12-21 to 2026-12-22 | `693b1783d986` + local tree `65455e353703` (binary `1b27b53ce4230886`) | One full campaign per template, first on two nodes, then four, then one. Each covered serving through C8, prefill, context through 512K, quality, API checks and greedy transcripts. |
| Qwen4-35B-A3B FP8 | 2026-12-21 | `2b086d740187` (binary `dc12ad799c8d61db`) | One full campaign per shipped template on one and two nodes. Five launches each cover C1 through C8, cold prefill, context through 512K, quality, API, transcripts and the plain and fixed-depth controls. |
| DeepSeek-V4.1-Flash-1214 EXL3 2.8 bpw | 2026-12-20 | `a83eed38a513` (binary `3898c699e0b5a9c0`) | Avifenesh on two and four nodes. Serving through C8 and C16 respectively, cold prefill, context through 512K, quality, API, isolation and plain controls. |
| Muse Glimmer 1.5 30B NVFP4 | 2026-12-19 | `0277e24d1a9a` (binary `2e11fda6bb5d36c9`) | One, two and four nodes. Each campaign measured serving, cold prefill, context scaling and greedy transcripts. [Results by class](model_cards/Muse-Glimmer-1.5-30B-NVFP4.md#measured-performance) |
| Ergo EXL3 3.08 bpw v2 performance | 2026-12-18 | `bf6d5b72cca5` (binary `eea4062f4bab53cf`) | Four nodes, one campaign (20:33–21:39 UTC). Adaptive DSpark at C1/C2/C4/C8, cold prefill, context through 512K and three C1 controls. Quality, API and transcript checks retain the December 15 results. |
| Shared decode kernels and scheduling | 2026-12-17 to 2026-12-18 | `21bfd49b998c` (binary `cc85f2509d54765e`) | 23 shipped templates, 89 launches. Full DeepSeek 1214 campaign and performance measurements for the other 22 configurations. |
| DeepSeek-V4.1-Flash-1214 MXFP4/FP8 | 2026-12-16 | `719572f06d5c` (binary `63e0786e84634b24`) | Four-node template as shipped, one `serve_campaign.py run` (01:41–02:41 UTC). Per-request DSpark, plain comparison and fixed depths 1–5. All eight launches passed the binary, swap and operation-stream checks. |
| Ergo EXL3 3.08 bpw v2 | 2026-12-15 | `27cf659b2d6f` + Ergo changes in `ec1caecd2d5f` (binary `1d77400e5c898fe0`) | Four nodes, one `serve_campaign.py run` (19:39–21:56 UTC). Adaptive DSpark at C1/C2/C4/C8, twelve cold probes, six context buckets through 512K, 564 quality items, API and transcript checks, and plain, full-seven and BF16 KV controls |
| Ergo EXL3 3.08 bpw | 2026-12-08 | `b0714e7e` (binary `008fe2df6eadceac`) | The four-node template as shipped, every row from one `serve_campaign.py run` (19:39 to 21:41 UTC): five classes at C1/C2/C4/C8, twelve cold prefill probes, the context matrix to the 481,280-token pool's limit, the 564-item quality set at four slots, the API check, the transcript checks with a boot without the draft model, and the plain, full-block and BF16 KV mode boots. Amazon's DSpark draft as a 4-bit EXL3 pack with its scheduled verify depth, a depth for each request. The ranks exchange activation slices (`engine.ergo_activation_gather`) and a prompt that prefills alone takes 2,048-token chunks |
| Inkling 2 Mini NVFP4/MXFP8 | 2026-11-29 | `96a26d8d` (binary `79b3dbbe209e01ae`) | The three templates as shipped (one, two and four nodes), every row from one `serve_campaign.py run` per template (four nodes 17:19 to 17:42 UTC, two nodes 17:42 to 18:13, one node 18:13 to 18:49): five classes at C1/C2/C4/C8, twelve cold prefill probes, the context matrix to each pool's limit, the 564-item quality set at eight slots, the API check, the transcript checks with a boot without the draft model, and the plain and full-block mode boots. The DFlash2 draft model with its scheduled verify depth, under the checkpoint's native activation recipe |
| Inkling 2 Mini NVFP4/MXFP8, loop guidance | 2026-11-25 | `754e7f87` plus the loop guidance working tree (binary `339cdb2c2a5c67da`) | The guided four-node template as shipped, every row from one `serve_campaign.py run` (19:21 to 19:52 UTC): five classes at C1/C2/C4/C8, twelve cold prefill probes, the context matrix to 512K, the 564-item quality set at eight slots, the API check, and the transcript checks with a boot without the draft model. Every request at the template's guidance strength of 0.3, with the bundled draft model and its scheduled verify depth, under the checkpoint's native activation recipe |
| MiniMax-M3.1-Flash NVFP4/MXFP8, four nodes | 2026-11-05 | `a40e587a8608` (binary `718a59bf8356b19c7d3ec63cd5bba644561cee2069ab4d3ac7fabb682ba6dbe3`) | One shipped-template campaign (18:34–20:18 UTC): native DSpark with adaptive verification and eight slots, five classes at C1/C2/C4/C8, twelve cold prefill probes, context timing through 512K, 164 HumanEval / 300 GSM8K / 100 extraction cases plus capped-response retries, API and transcript isolation, and fresh plain/full-seven C1 controls. All four boots ran the recorded binary with zero swap on every rank (head swap disabled for the window; swap-limited serving scopes), all cold probes had zero cached tokens, operation streams matched, the fabric was otherwise idle, and production and head swap were restored once after validation. Replaces the earlier sixteen-slot plain template's row set. |
| GLM-5.3-Flash NVFP4/FP8, four nodes | 2026-10-29 | `11fe1807`, the 0.1.0 release build (binary `1960b127b308e83e`), tree at `8216f398` (documentation commits only beyond the build) | The four-node template as shipped, every row from one `serve_campaign.py run` (00:59 to 01:51 UTC): five classes at C1/C2/C4/C8, three cold probes each at 512/2K/8K/32K, the context matrix through 512K on the 768K pool, the 300-item quality set, the API, greedy-transcript and isolation checks, and the plain boot (5/5 classes matched). Every rank at zero swap before and after, zero cached tokens in the twelve cold probes, matching operation streams. Replaces the 2026-10-06/07 and 2026-10-13 rows, which ran with fixed prefill budgets and kept only the C1 decode rate |
| GLM-5.3-Flash NVFP4/FP8, two nodes | 2026-10-28/29 | `11fe1807`, the 0.1.0 release build (binary `1960b127b308e83e`), tree at `acd81cf1` (documentation commits only beyond the build) | The two-node template as shipped, every row from one `serve_campaign.py run` (23:21 to 00:15 UTC): five classes at C1/C2/C4/C8, three cold probes each at 512/2K/8K/32K, the context matrix to the 160K pool, the 300-item quality set, the API, greedy-transcript and isolation checks, and the plain boot (5/5 classes matched). Both ranks at zero swap before and after, zero cached tokens in the twelve cold probes, matching operation streams. Replaces the 2026-10-06/07 row, which ran with fixed prefill budgets and kept only its C1 decode rate |
| DeepSeek-V4.1-Flash-1017 EXL3 3.5bpw | 2026-10-23 | `b423d5db` plus the day's second program in the working tree (binary `9a179b15a6de02fa`) | The EXL3 3.5 bpw template as shipped on four nodes after the day's second program — sixteen slots on the family's 96-row decode batch (the morning's twelve on 64), the balanced expert slices, the fused split reduce, the deep slot ring, the 128-row dense tile, a 4,096-token first prefill chunk, the expert-run slot form with its 64-row run groups, the attention split groups merged in L2, the tiled router and mHC dots from sixteen rows, the tensor-core GEMV's one split chain to 128 rows, the verify schedule's row and base costs measured on the pack (2.95 / 19.9 ms) and the five-draft DSpark block under the schedule's three options (1, 3, 5; `engine.mtp_depth` 5, `engine.mtp_schedule_options` 3) — in one `serve_campaign.py run` on 2026-10-24 00:06–00:54 UTC (with the five DSpark mode boots: plain and fixed depths 1/2/3/5 through `--no-mtp-schedule`): five classes at C1/C2/C4/C8, three cold probes each at 512/2K/8K/32K, the context matrix to 512K, the 300-item quality set, the API, greedy-transcript and isolation checks, every rank at zero swap, zero cached tokens in the 12 cold probes, matching operation streams in 7/7 launches. The day's earlier campaigns (six slots on `c7efb833f88a06e3`, twelve on `dde85abfaa953cc1` and `6f8bccfa5b70efef`, sixteen at depth 4 on `9a179b15a6de02fa`) are superseded by this row set; the [model card](model_cards/DeepSeek-V4.1-Flash-1017-EXL3-3.5bpw.md) keeps them beside the release's |
| Flint FP8/NVFP4 | 2026-10-22 | `b3f9b538` (binary `15ac3372bb2e3230`) | The three templates as shipped (one, two and four nodes), every row from one `serve_campaign.py run` per template: C1/C2/C4/C8, twelve cold prefill probes, the context matrix to the 262,144 positional ceiling, the 300-item quality set with the first use of the retry beyond the cap, the API, greedy-transcript and isolation checks; every rank at zero swap, zero cached tokens in the cold probes, matching operation streams; the resident image cache off (boot path only). An earlier run of the one-node template on `4709d8d6` exposed the model-opened `<think>` defect fixed in `b3f9b538` and is not tabled |
| Qwen3.8-Flash-Next FP4-Local | 2026-10-21 | `7c3086939006` (binary `c8f6aaf59ce5d08a`); HumanEval scorer `9b7439b5` | The one-node template as shipped, all inference from one `serve_campaign.py run`: C1/C2/C4/C8, twelve cold prefill probes, context through 512K, 164 HumanEval / 300 GSM8K / 100 extraction cases, API and transcript checks. Saved HumanEval answers were re-scored after fixing supplied-context handling; answers and inference are unchanged. Both boots had zero swap and matching operation streams. |
| DeepSeek-V4.1-Flash-1017 | 2026-10-20 | `283a52f7` (binary `f4e9e9cdb16acf86`) | The 1017 template as shipped on four nodes, every row from one `serve_campaign.py run` (with the five DSpark mode boots: plain and fixed depths 1/2/3/5 through `--no-mtp-schedule`): five classes at C1/C2/C4/C8, three cold probes each at 512/2K/8K/32K, the context matrix to 512K, the 300-item quality set, the API, greedy-transcript and isolation checks, every rank at zero swap, zero cached tokens in the 12 cold probes, matching operation streams. The six-slot template's C8 cell is six live requests and two queued, with a three-repeat spread the [model card](model_cards/DeepSeek-V4.1-Flash-1017.md) measures ("The six-slot template at C6 and C8"); the 2026-10-19 rows (`0d69d565`, binary `9350b38a1e5b4908`) and the `engine.index_topk` 2048 set are priced in the model card, not tabled here |
| Qwen3.8-27B refresh | 2026-10-17/18 | `8e5e7d42` (the NVFP4 rows, 2026-10-17) / `aa88b8f7` (the FP8 rows, 2026-10-18, on the fp8 K/V pool) | FP8 and NVFP4 at worlds 1/2/4 on the templates as shipped (the fp8 K/V pool — the mixed release's shipped scales, unit scales on the FP8 release — the fp8 prefill attention and the native activation recipe on both; the pools and prefix arenas sized to the node), five classes at C1/C2/C4/C8, cold 2K/8K/32K prefill, the context matrix to 256K, the 300-item quality set, the API and greedy-transcript checks, the adaptive prefill defaults |
| Swift 1.5 Qwen3.8-Flash-Next NVFP4 | 2026-10-17 | `1cc9fefc` | Community checkpoint `a00c7c2f` on two nodes, MTP4, five classes at C1/C2/C4/C8, three cold probes each at 2K/8K/32K, adaptive prefill within 4K busy/idle caps |
| Qwen3.8-Flash-Next QAD export | 2026-10-14 | `347c386f` plus the QAD export working tree | The rows for the local-inference-lab QAD export on one node (C1–C8, cold prefill, decode modes, 0–128K context, quality), measured with the adaptive prefill defaults of 2026-10-12 |
| Qwen3.8-27B quant comparison | 2026-10-11 | `d12e7e9f` decode / `510542a4` prefill | Matched FP8 / NVFP4 / FP8 at worlds 1/2/4, five classes at C1/C2/C4/C8, cold prefill, all-rank profiling and four-node context decode |
| GLM-5.3 Mixed346 checkpoint | 2026-10-10 | `41e3216d` plus the Mixed346 working tree | The rows for GLM-5.3 Mixed346 GPTQ H32 A8 g128 (C1–C8, cold prefill, context buckets, quality); measured on the four nodes with the fp8-KV template after the kernel round of 2026-10-10 (the int8 tensor-core tile, the 3/6-bit cooperative pieces, the fused norm); the Int4/Int8 and NF4I8 references are the 2026-10-09 rows on the same binary lineage |
| GLM-5.3 NF4I8 checkpoint | 2026-10-09 | `41e3216d` plus the NF4I8 working tree | The rows for GLM-5.3 NF4I8 H32 g128 (C1–C8, cold prefill, context buckets, quality), measured without the rank-0 CUDA-connections setting; the same binary measures the int4/int8 fp8-KV deployment at 3.896 / 17.866 / 76.439 s cold prefill and the same decode steps (its table rows are the 2026-10-07 binary's: 3.555 / 17.188 / 74.270) |
| Prefill benchmark completion | 2026-10-07–08 | `90ebbf1` plus both recorded kernel patches | All 46 targeted groups complete across seven affected configurations |
| Prefill efficiency follow-up | 2026-10-07 | `90ebbf1` plus recorded kernel patches | Matched before/after cold-prefill comparisons for two-node GLM Flash, full-GLM FP4 KV and two-node MiMo; corrected results retained below |
| Matrix refresh | 2026-10-06–07 | [`a3ebc21`](https://github.com/HawkBearPig/dgpp/commit/a3ebc21a7c245eb736cc799fcf87a2c97ed8f7c9); final runs use [`07a32fb`](https://github.com/HawkBearPig/dgpp/commit/07a32fb912a264de1ea52801ffee127d8bc05235) | All 29 deployments complete: C1/C2/C4/C8, decode modes, cold prefill and context scaling |
| DeepSeek-V4.1 prefill batching | 2026-10-07 | [`07a32fb`](https://github.com/HawkBearPig/dgpp/commit/07a32fb912a264de1ea52801ffee127d8bc05235) | Both DeepSeek-V4.1 deployments were rerun. Unaffected model-family measurements were retained |
| Full-GLM score fusion | 2026-10-07 | [`21b91a3`](https://github.com/HawkBearPig/dgpp/commit/21b91a39f999cef0c94579a3240b62b07854a80b), [`0b10cbe`](https://github.com/HawkBearPig/dgpp/commit/0b10cbeaed1b7c51d854ec2f3a23729cb7b91c35) | Affected full-GLM prefill groups were rerun. Unchanged measurements from the earlier fixed binary were retained |
| Before the scaling fix | 2026-10-06 | `50309fd` + route-trace fix | Verified short-prompt GLM Flash measurements use an unchanged code path and pass the reuse audit. Earlier affected measurements are retained only as baselines |
| Original campaign | 2026-09-22 | `a3ed8994a34c` | GLM, Qwen Flash-Next and DeepSeek-V4.1 quality/correctness |
| MiMo | 2026-09-22/23 | `a895db96bb17` + recorded changes | Quality/correctness |
| Qwen AutoRound | 2026-09-29 | Campaign revisions recorded per run | Quality/correctness |
| DeepSeek-V4 | 2026-10-02 | `904f76c8519a` + recorded changes | Historical quality/correctness and llama-benchy |
| Qwen 27B | 2026-10-05 | Morning: `5b57904274d3` + recorded changes; evening: `dc52f66` | Quality/correctness and earlier performance |

[Performance](#serving-performance) · [Configuration](#hardware-and-configuration) · [Method](#workload-and-timing) · [Decode modes](#decode-modes) · [Quality](#quality-and-correctness) · [Long context](#long-context) · [Reproduce](#reproduce)

## Serving performance

Rates are tokens per second. Ranges span the medians of five prompt classes, with three repetitions per class. **C** is the number of concurrent client requests. Every deployment is tested at **C1, C2, C4 and C8**.

| Metric | Timing scope |
|---|---|
| Decode tok/s (C1 to C8) | The engine's decode steps only: every request's generated tokens over the decode time the group took; prefill, its first output token and queueing excluded. The throughput figure; the serving table's concurrency columns |
| Wall tok/s (C1 to C8) | Total completed output divided by the request group's wall time, prefill and queueing included: the service-level view, in its own table below the serving table, never in the decode columns' place |
| Cold prefill seconds | Median engine prefill time of three distinct uncached prompts at each approximate target length; the prefill figure, reported separately from decode |

Client concurrency counts submitted requests. Slots limit how many can
run at once. For example, at C8 on a four-slot deployment, four requests
can decode while four wait. Only the wall rate includes queueing.

Both [NemoChonk Flash campaigns](model_cards/NemoChonk-Flash-422B-A24B-Preview.md#four-node-performance)
used the same release binary with the optional WY kernels. The
[published source](https://github.com/HawkBearPig/dgpp/commit/be32b1578389ce23b8919f5f5b15df2e66332bfa)
differs from the measured tree `1d1da2af2ad12b05b232597e7f7b89f4ffca313b`
only in Markdown files. Server SHA-256 was
`dd4e1e016ee60bff8483c577fda0503e009f3dd5b0a83cbabf631b56362a1a56`.
The standard template keeps the original BF16 backbone. Fast enables
lossy WY recurrence and MXFP8 projections for eligible text prefill
passes. Both use the same draft policy and decode arithmetic.

Each template ran alone on the four-node fabric with one serving launch
and one plain launch. All ranks ran the recorded binary with zero process
swap. All four sets of operation streams matched. Both campaigns used
the same prompt hashes for the decode, cold prefill and context sweeps.
All 24 cold probes and all 12 initial context requests had zero cached
tokens. Both deployments returned 225 visible answers in the serving
sweep. In each run the 45 JSON responses contained 348 complete
objects. The cluster started and finished idle.

The [Ling 3.3 Flash campaign](model_cards/Ling-3.3-flash.md) used
`92db2915c09df441a90f59c42a46f9ea41f8c972` with the release server
built at `8174363b4d2e10ce06aa58884789e4580176a6c5`, SHA-256
`ccf157e41bed7b8cc30cecb85fae9d27ece011eb0609db299f103cde2836a20a`.
The server sources were unchanged between those revisions. The build's
`.dirty` suffix came from an edit to a microbenchmark excluded from the
build. The Xylolabs target was `9a343b5141d6b432f25f52dc97b1983a8b080189`
and the inclusionAI drafter was `75169994ab632375fed7c84011b090390ab04abc`.

Both launches used the same binary on every rank before and after
measurement. Process and cgroup swap stayed at zero. All four operation
streams matched at each shutdown. The fabric was otherwise idle, and
production was already stopped and remained stopped.

All 225 serving requests generated 256 visible tokens each. The 45 JSON
replies contained 264 complete objects. The 12 cold prefill probes
computed 512–530, 2,052–2,099, 8,187–8,246 and 33,019–33,111 input
tokens at the four targets. These probes and the six initial context
requests reported zero cached tokens.

The [Hy4.1-flash campaign](model_cards/Hy4.1-flash.md) used the four-node
template with adaptive DFly2.1 and a maximum of three proposals per request.
One launch covered the entire row set from 06:02 to 08:21 UTC on December 26.
The release build used source `12f9d43f93651871f37e7a93eb92fd1bd5987f7f`
and server SHA-256
`fa28a36c383e3a23289d1307f6653a29d8052ef2eb6688efe02a380403545a33`.
All four ranks had the same binary and zero process swap before and
after the run. Operation streams matched at shutdown. All twelve cold
prefill probes and five cold context requests had zero cached tokens.
The fabric was otherwise idle. The checkpoint revision was
`0db369642c550cab91645d0c4a6bc1739da2ac0c`.

The [Nano campaigns](model_cards/NemoChonk-Nano-95B-A7B-Preview.md#measurements)
used the release build of source tree
`65455e35370395fee18d70c73e7dee83bef2d14c` on base
`693b1783d9866dfd31f5e553d354f077dacc41e4`. The locally staged tree
is preserved in [commit `a6b9db91dbcd`](https://github.com/HawkBearPig/dgpp/commit/a6b9db91dbcd930d4f322fd802c11fc92d3b7bc1).
Every rank served binary SHA-256
`1b27b53ce423088614c58bb7f4958a924098fc27e7bc5541823f4c297dac41ef`.
Each template ran in isolation with fixed three-token drafting, then
booted without drafting for the plain transcript comparison. All ranks
had zero swap before and after each boot and identical operation streams
at shutdown. All 36 prefill probes and 18 cold context requests started
with zero cached tokens. The fabric was otherwise idle throughout the
23:02–00:19 UTC window. No deployment was running before or after it.

The [Qwen4 campaigns](model_cards/Qwen4-35B-A3B-FP8.md#measurements) used
checkpoint `96ea0a8503cae69ab63ba4710bce595e50d2998e`, release-preset source
`2b086d740187341f1819af4a4b94bcc3d86312e2` and server SHA-256
`dc12ad799c8d61db66c8f8335a6b1efaa28b0575569c2a84602dddee47636e16`.
The two-node RoCE and one-node campaigns ran in sequence on an otherwise
idle fabric. All ten launches had matching rank operation streams at
shutdown. Each rank ran the recorded binary with zero swap before and
after measurement. Production was already stopped and remained stopped.

All 24 short prefill probes and 12 cold context requests reported zero
cached tokens. Prompt hashes, token counts and answers for all 60 prefill
and context requests, including repeats, matched the December 17 runs at
`21bfd49b998c`. With 261,654 prompt tokens, cold prefill fell from 126.647
to 108.212 seconds on one node and from 106.637 to 86.990 on two. At
523,780 tokens it fell from 351.504 to 259.275 seconds on one node and
from 314.804 to 225.406 on two. These are single cold observations per
context bucket. The code class in the decode sweep changed prompt format
as described in [Workload and timing](#workload-and-timing).

The [Avifenesh 1214 campaigns](model_cards/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw.md#measured-performance)
used source `a83eed38a513fa8a2827f1fa2c3f4e7cd714ce4e` with release-preset server
SHA-256 `3898c699e0b5a9c01a6177f9a12e0c6bd336404f3127526bf164cd868bef553e`.
Both templates ran on an otherwise idle fabric. Every rank had zero
process swap and the expected binary hash before and after each run.
Operation streams matched on all four launches, including both plain
controls. All 24 cold probes and all 12 initial context requests had
zero cached tokens. Production was idle before and after the campaigns.

The Muse Glimmer campaigns used release-preset build
`0277e24d1a9a1f77668a57ce3e485313faafd464` with server SHA-256
`2e11fda6bb5d36c95fc93992ef96c08c161385df05bb6a3ed7f61f6a1cc82699`.
All ranks ran that binary with zero swap at both checks. Operation
streams matched at shutdown for each deployment and its plain control.
All 36 cold prefill prompts and the first prompt in every context
bucket reported zero cached tokens. The fabric was otherwise idle.
Production was already stopped and remained stopped.

The five classes used text completions. All 675 replies contained
visible output and zero reasoning tokens. The campaigns omitted the
quality suite and generic API checks.
The [model card](model_cards/Muse-Glimmer-1.5-30B-NVFP4.md#measured-performance)
gives the class medians, measured timings and transcript checks.

The December 18 Ergo v2 run used release-preset build
`bf6d5b72cca5f525cfde25ec25aefcc6724b6826` with server SHA-256
`eea4062f4bab53cf93d17523a79ab286a046ba9955e7e2381de212e5bb01ad76`.
All four launches used this binary on every rank. Process and cgroup
swap stayed at zero and the operation streams matched at each shutdown.
All 12 cold prefill probes and the first request at each of six context
lengths reported zero cached tokens. The fabric was otherwise idle.
The hourly package checks ran between the default and plain launches.
Production was already stopped and stayed stopped.

Compared with December 17, 19 of 20 default decode medians rose.
C1 chat rose from 30.90 to 31.73 tokens/s (+2.69%). C4 prose fell
from 66.58 to 66.46 (−0.19%). The geometric mean of all 20 rates
rose 1.47%. All 225 default replies and 45 control replies matched
their previous runs. Cold 32K prefill fell from 42.369 to 42.180 seconds.
The 512-token median rose by 0.5 ms. The
[comparison by class](experiments/ergo-decode-profile.md#campaign-comparison)
covers both December baselines and the host policy change.

The December 17–18 refresh across 23 templates used release-preset build
`21bfd49b998c2f90db8b7a901cb41120362f066d` with server SHA-256
`cc85f2509d54765ecd12c58ef49f325f3f4467a8f2ed4bef1b1cc4043625d331`.
Each template ran separately on the idle fabric. Every rank ran this
binary under a zero-swap limit and reported zero swap at both checks.
All 89 launches had matching rank operation streams. All 276 cold
prefill probes and the first request in each of 128 context buckets
reported zero cached tokens. Production was already stopped before
the measurements and remained stopped afterward.

DeepSeek 1214 uses the same 225 serving inputs and 12 prefill prompts as
the December 16 comparison. C1 chat rose from 66.1 to 76.5 decode tokens/s.
At C8 the geometric mean of the five class medians rose from 189.89 to
257.69 tokens/s. Cold 32K prefill fell from 10.731 to 3.444 seconds.
Other historical comparisons may differ in checkpoint, prompt calibration,
slot count, cache or draft settings.

The remaining October results include the draft-head screen refresh and
the prefill fixes listed below. The diagnostic follow-ups used two cold prompts
per length. The two-node GLM Flash 256K row used two at 2K and 8K and
three at 32K.

The Swift 1.5 row was measured on 2026-10-17 with the
[two-node template](../deploy/cluster_qwen-3.8-flash-next_nvfp4-swift15_w2.example.json),
source `1cc9fefc` and checkpoint revision
`a00c7c2ff7029a1d6a63d78e98a1fdca4a576fba`. It retains the contributor's
MTP4 configuration, the exact draft head, a 1M-token shared BF16 KV pool
and a 42 GiB prefix cache. Adaptive prefill uses 4,096-token busy/idle caps.
The release build ran with resident-image caching off, zero-swap scopes on
both ranks and `CUDA_DEVICE_MAX_CONNECTIONS=32` on rank 0. Both rank
operation streams matched at shutdown. Five-second memory samples recorded
zero process and cgroup swap on both ranks, with no OOM events.

All 225 measured decode requests succeeded and their scheduler counters
reconciled; thinking was disabled. Cold-prefill input lengths were
2,022–2,049 / 7,999–8,215 / 32,282–32,344 tokens, with zero cached tokens
in all nine probes. These are absolute measurements of this configuration;
no matched NVIDIA comparison, draft-depth sweep or long-context campaign
was run. See the [checkpoint and serving notes](model_cards/Qwen3.8-Flash-Next-Swift1.5-NVFP4.md).

Rows with a dash in the higher concurrency columns retain the original
C1 measurement. Flash-Next FP4-Local maps its n-gram table from local
storage. Its QSA scorer reuses key stripes, but indexer work still
grows quadratically with cold prompt length. See the
[checkpoint and shared-path notes](fp4local_plan.md).

The Ergo EXL3 3.08 bpw row measures v1. It uses the four-node template
as shipped at `b0714e7e`, checkpoint
`HawkBearPig/Ergo-EXL3-3.08bpw` at
`dc4d327fa188f56324d341ff0f180f5f093dde1e`, draft pack
`HawkBearPig/Ergo-dspark-EXL3-4bit-english-code` at
`9fc9ead0bbf81ace6b3ec776227f7c939b8bc494` and server SHA-256
`008fe2df6eadceac65f8969cc8e76c24bc21ef570fd81292828ac4a9d72d309c`, a
release-preset build of that revision with the working tree's uncommitted
chat-template engine changes, which Ergo's prompt path does not use. The
template turns the activation exchange on: each rank holds the experts'
down projections by its output rows and the ranks gather activation
slices. A prompt that prefills alone takes 2,048-token chunks. The model
decodes with the DSpark
draft: a pass commits between one and eight tokens, the schedule chooses
how many proposals each request verifies, and a batch holds a different
depth for each of its requests. The template has four slots, so its C8
columns are four requests decoding while four wait. The decode columns of
the long-context table are a time per pass and the tokens per second those
passes committed. Thinking was off in the serving and prefill probes. The
fabric was otherwise idle, every cold probe had zero cached tokens, every
rank held zero swap on the binary under test, and the ranks' operation
streams matched at teardown. The pool seats 481,280 tokens, so the 512K
context bucket reads Limit. See [the model's notes](ergo_plan.md).

The [v2 template](../deploy/cluster_ergo_exl3-3.08bpw-v2_w4.example.json)
uses `HawkBearPig/Ergo-EXL3-3.08bpw-v2` at
`4e6532c07de6f25e4cf09ac5fd71e66265c87825` and the same DSpark draft
revision as v1. The December 18 performance run covers v2. The v1 results
retain the December 8 build. See the [v2 measurements and configuration](model_cards/Ergo-EXL3-3.08bpw-v2.md)
for the earlier controlled comparison.

The one-, two- and four-node [Inkling 2 Mini](model_cards/Inkling-2-Mini.md)
deployments use DFlash2 with a 2,048-token draft window. The separate
four-node [loop guidance](model_cards/Inkling-2-Mini.md#loop-guidance)
row uses a strength of 0.3, reruns the last six layers and checks DSpark
proposals against the guided prediction. Its pool holds 1,376,256 tokens,
compared with 1,572,864 on the unguided four-node deployment.

[Qwen4-35B-A3B](model_cards/Qwen4-35B-A3B-FP8.md) uses two draft
tokens and a mapped n-gram table on one node. The two-node deployment
holds the table in memory and verifies three drafts. In the two-node
C1 sweep, the three-draft setting averaged 132.8 decode tokens/s across
the five class medians. The two-draft control averaged 122.0, one draft
102.0 and plain decoding 65.7.

The four-node DeepSeek-V4.1-Flash-1214 run used checkpoint
`1589ebaad349c28fa53ee02584ff0b48c1728522`. Eight slots shared
1,048,576 KV tokens. The ranks reused resident weights and mapped
both Engram tables on local NVMe. All 20 decode medians increased
from December 16. Each build repeated its own answers consistently.
Only 24 of 225 replies matched across builds in text, token count and
finish reason. See the [class comparisons](model_cards/DeepSeek-V4.1-Flash-1214.md#four-node-performance)
and [numerical checks](experiments/flash-1214-decode.md).

<!-- BEGIN serving -->

| Model / weights | Nodes | Options | C1 decode tok/s | C2 decode tok/s | C4 decode tok/s | C8 decode tok/s | Cold prefill s: ~2K / ~8K / ~32K |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Muse Glimmer 1.5 30B NVFP4 | 1 | native activations, DFlash2 fixed 7, 512K BF16 KV, 8 slots | 21.4–62.0 | 46.7–119.4 | 80.5–185.8 | 131.4–296.8 | 0.948 / 4.993 / 19.933 |
| Muse Glimmer 1.5 30B NVFP4 | 2 | native activations, DFlash2 fixed 7, 512K BF16 KV, 8 slots | 40.5–109.7 | 73.2–184.1 | 130.8–267.5 | 203.4–503.9 | 0.712 / 3.427 / 14.333 |
| Muse Glimmer 1.5 30B NVFP4 | 4 | native activations, DFlash2 adaptive 1–7, 512K BF16 KV, 8 slots | 71.9–185.9 | 122.8–346.5 | 195.9–358.4 | 316.3–648.3 | 0.583 / 2.642 / 10.491 |
| NemoChonk Flash Preview MXFP4/BF16 | 4 | standard, 1M FP8 KV, 8 slots, adaptive MTP ≤7 | 41.2–87.3 | 74.1–122.2 | 119.2–174.9 | 180.0–256.8 | 0.896 / 2.826 / 11.264 |
| NemoChonk Flash Preview MXFP4/BF16 | 4 | fast (lossy WY + MXFP8), 1M FP8 KV, 8 slots, adaptive MTP ≤7 | 41.2–87.4 | 74.2–122.1 | 119.0–175.4 | 180.2–257.5 | 0.898 / 2.819 / 9.379 |
| GLM-5.4 Xylolabs EXL3 3.0 bpw | 4 | 80K FP8 KV, 8 slots, adaptive DFlash2 ≤7 | 25.0–52.1 | 36.9–64.3 | 46.2–65.9 | 60.5–66.5 | 5.886 / 22.974 / 94.391 |
| GLM-5.4 HawkBearPig EXL3 4.00 bpw v2 | 4 | 80K FP8 KV, 8 slots, adaptive DFlash2 ≤7 | 24.8–42.9 | 32.1–53.4 | 40.3–53.6 | 49.1–54.0 | 7.123 / 27.296 / 111.446 |
| GLM-5.4 HawkBearPig EXL3 4.00 bpw v2 | 4 | 80K FP8 KV, 8 slots, plain | 16.7–16.7 | 25.1–25.5 | 35.1–35.9 | 45.6–48.5 | 7.039 / 27.173 / 111.628 |
| Ling 3.3 Flash NVFP4 | 4 | 1M BF16 KV, 8 slots, DSpark adaptive 0/3/5 | 37.7–88.2 | 60.6–120.0 | 84.2–147.1 | 113.3–178.9 | 1.565 / 5.674 / 23.386 |
| Hy4.1-flash BF12 | 4 | 256K BF16 KV, 8 slots, adaptive DFly2.1 ≤3 | 53.2–84.6 | 69.1–117.4 | 100.6–130.7 | 136.9–184.8 | 1.034 / 3.490 / 13.304 |
| NemoChonk Nano Preview MXFP4/MXFP8 | 1 | native activations, 1M FP8 KV, 8 slots, MTP 3 | 39.9–69.7 | 65.9–114.8 | 102.0–156.6 | 140.9–220.3 | 0.654 / 2.347 / 9.083 |
| NemoChonk Nano Preview MXFP4/MXFP8 | 2 | native activations, 1M FP8 KV, 8 slots, MTP 3 | 65.4–114.1 | 109.7–197.4 | 167.2–262.6 | 257.2–394.5 | 0.460 / 1.687 / 6.530 |
| NemoChonk Nano Preview MXFP4/MXFP8 | 4 | native activations, 1M FP8 KV, 8 slots, MTP 3 | 113.9–189.4 | 193.6–345.7 | 296.4–479.2 | 445.7–679.3 | 0.363 / 1.367 / 5.274 |
| MiniMax-M3.1-Flash NVFP4/MXFP8 | 4 | native activations, DSpark adaptive 1/3/5/7, 2M NVFP4 KV, 8 slots | 30.0–51.4 | 46.2–68.6 | 62.6–85.7 | 94.6–108.0 | 1.991 / 7.052 / 28.247 |
| GLM-5.3-Flash NVFP4/FP8 | 2 | 160K FP8 KV, 4 slots | 35.6–45.5 | 49.8–60.2 | 68.0–75.0 | 65.9–70.2 | 2.019 / 7.463 / 30.661 |
| GLM-5.3-Flash NVFP4/FP8 | 2 | 256K FP8 KV, 2 slots | 30.7–36.1 | — | — | — | 1.976 / 8.178 / 35.025 |
| GLM-5.3-Flash NVFP4/FP8 | 4 | 768K BF16 KV, 4 slots | 66.9–78.0 | 92.0–110.1 | 124.9–137.5 | 120.6–131.1 | 1.336 / 4.901 / 20.547 |
| GLM-5.3-Flash FP8 | 4 | 384K BF16 KV, 4 slots | 46.7–51.5 | — | — | — | 1.334 / 5.686 / 24.491 |
| GLM-5.3-Flash FP8 | 4 | 512K BF16 KV, 4 slots, 2 GiB prefix cache | 46.8–51.6 | — | — | — | 1.356 / 5.716 / 24.507 |
| Qwen3.8-Flash-Next NVFP4 | 1 | FP8 dense | 43.5–51.9 | — | — | — | 1.363 / 4.522 / 18.054 |
| Qwen3.8-Flash-Next NVFP4 | 1 | BF16 dense | 31.2–38.0 | — | — | — | 1.392 / 6.116 / 19.055 |
| Qwen3.8-Flash-Next NVFP4 | 2 | FP8 dense | 62.3–74.9 | — | — | — | 2.130 / 7.873 / 28.829 |
| Qwen3.8-Flash-Next NVFP4 | 2 | FP8 dense, YaRN 512K, 2 slots | 65.0–75.9 | — | — | — | 1.830 / 7.145 / 28.795 |
| Qwen3.8-Flash-Next NVFP4 (RadixArk) | 1 | FP8 dense, 256K BF16 KV, 4 slots, MTP2 | 44.2–61.0 | — | — | — | 1.358 / 4.602 / 18.234 |
| Qwen3.8-Flash-Next NVFP4 (RadixArk) | 2 | FP8 dense, 512K BF16 KV, 4 slots, MTP4 | 52.1–96.9 | — | — | — | 1.870 / 7.179 / 28.922 |
| Qwen3.8-Flash-Next NVFP4 (Swift 1.5) | 2 | FP8 dense, 1M BF16 KV, 4 slots, MTP4 | 54.2–106.1 | — | — | — | 1.408 / 4.653 / 16.700 |
| Qwen3.8-Flash-Next FP8 | 2 | 256K BF16 KV, 4 slots, MTP3 | 51.9–86.5 | 70.7–117.8 | 103.5–162.1 | 98.3–165.4 | 1.008 / 3.660 / 14.671 |
| Qwen3.8-Flash-Next FP8 | 4 | 1,028K BF16 KV, 4 slots, MTP3 | 83.2–132.5 | 109.6–184.2 | 175.6–270.2 | 163.8–283.5 | 0.841 / 3.184 / 12.873 |
| Qwen3.8-Flash-Next AutoRound int4/int8 | 1 | 256K BF16 KV, 4 slots, MTP3 | 43.4–69.8 | — | — | — | 1.276 / 4.356 / 17.159 |
| Qwen3.8-Flash-Next AutoRound int4/int8 | 1 | 256K BF16 KV, 4 slots, MTP3, prefill optimizations on | 44.2–71.6 | 59.9–105.0 | 94.2–137.9 | 89.0–145.9 | 1.203 / 4.339 / 17.468 |
| Qwen3.8-Flash-Next NVFP4 (QAD) | 1 | MXFP8 dense, resident n-gram table, 128K BF16 KV, 4 slots | 41.1–50.2 | — | — | — | 1.412 / 5.236 / 21.477 |
| Qwen3.8-Flash-Next FP4-Local | 1 | MXFP8 dense, mapped n-gram table, 1M FP8 KV, 4 slots, MTP3 + lookup | 38.3–82.2 | 61.7–113.4 | 81.7–143.4 | 77.5–154.7 | 1.342 / 4.660 / 18.991 |
| GLM-5.3 int4/int8 | 4 | 120K BF16 KV, 8 slots | 28.3–31.4 | — | — | — | 3.493 / 16.219 / 70.249 |
| GLM-5.3 int4/int8 | 4 | 208K FP8 KV, 8 slots | 27.0–30.4 | — | — | — | 3.555 / 17.188 / 74.270 |
| GLM-5.3 int4/int8 | 4 | 256K FP4 KV, 8 slots | 27.4–30.5 | — | — | — | 3.770 / 17.180 / 74.988 |
| GLM-5.3 NF4I8 H32 g128 | 4 | 272K FP8 KV, 8 slots | 27.1–30.6 | — | — | — | 3.872 / 17.915 / 76.522 |
| GLM-5.3 Mixed346 H32 A8 g128 | 4 | 272K FP8 KV, 8 slots | 29.2–41.1 | 42.7–45.2 | 58.0–62.9 | 69.2–77.6 | 3.763 / 14.035 / 59.035 |
| DeepSeek-V4.1-Flash MXFP4/FP8 | 4 | 128K compressed KV, 6 slots | 42.1–77.9 | — | — | — | 1.483 / 5.037 / 19.869 |
| DeepSeek-V4.1-Flash MXFP4/FP8 | 4 | 1M compressed KV, 6 slots | 41.8–78.2 | — | — | — | 1.472 / 4.946 / 19.545 |
| DeepSeek-V4.1-Flash-1017 MXFP4/FP8 | 4 | 1M compressed KV, 8 slots | 72.2–147.3 | 106.7–222.3 | 145.1–235.1 | 200.7–331.5 | 0.512 / 1.057 / 3.624 |
| DeepSeek-V4.1-Flash-1214 MXFP4/FP8 | 4 | 1M compressed KV, 8 slots | 73.7–143.9 | 107.1–210.2 | 143.7–237.5 | 193.4–330.5 | 0.512 / 1.056 / 3.444 |
| DeepSeek-V4.1-Flash-1214 EXL3 2.8 bpw | 2 | 1M compressed KV, 4 slots | 54.1–98.6 | 72.9–150.5 | 96.6–168.0 | 95.5–171.9 | 1.075 / 3.352 / 11.746 |
| DeepSeek-V4.1-Flash-1214 EXL3 2.8 bpw | 4 | 1M compressed KV, 16 slots | 84.1–163.3 | 121.5–230.5 | 167.0–275.5 | 224.7–351.4 | 0.745 / 2.549 / 9.623 |
| DeepSeek-V4.1-Flash-1017 EXL3 3.5bpw | 4 | 1M compressed KV, 16 slots | 67.5–142.6 | 105.4–198.1 | 149.2–224.6 | 195.7–297.5 | 1.040 / 3.344 / 12.902 |
| DeepSeek-V4-Flash MXFP4/FP8 | 2 | 1M BF16 KV, 4 slots | 40.8–73.6 | — | — | — | 2.006 / 7.586 / 36.786 |
| DeepSeek-V4-Flash MXFP4/FP8 | 4 | 1M BF16 KV, 6 slots | 65.7–128.2 | — | — | — | 1.309 / 5.226 / 27.327 |
| MiMo-V2.6-Flash MXFP4/FP8 | 2 | 128K BF16 KV, 4 slots | 43.4–49.0 | — | — | — | 1.567 / 5.512 / 25.825 |
| MiMo-V2.6-Flash MXFP4/FP8 | 2 | 256K FP8 KV, 4 slots | 40.5–47.0 | — | — | — | 1.559 / 5.573 / 27.945 |
| MiMo-V2.6-Flash MXFP4/FP8 | 4 | 128K BF16 KV, 4 slots | 74.4–85.1 | — | — | — | 1.105 / 3.966 / 17.627 |
| MiMo-V2.6-Flash MXFP4/FP8 | 4 | 1M BF16 KV, 4 slots | 74.8–85.7 | — | — | — | 1.087 / 3.887 / 17.454 |
| Qwen3.8-27B FP8 | 1 | DFlash2 drafter, FP8 head, native activations, 768K FP8 KV, fp8 prefill attention, 8 slots | 20.7–48.1 | 34.9–85.2 | 59.3–122.8 | 92.6–212.5 | 1.927 / 6.507 / 27.003 |
| Qwen3.8-27B NVFP4 | 1 | DFlash2 drafter, FP8 head, 1M FP8 KV, fp8 prefill attention, 8 slots | 24.9–59.9 | 43.3–109.2 | 77.1–151.8 | 128.3–258.4 | 1.182 / 4.066 / 16.909 |
| Qwen3.8-27B FP8 | 2 | DFlash2 drafter, FP8 head, native activations, 2M FP8 KV, fp8 prefill attention, 8 slots | 37.0–86.6 | 59.3–147.5 | 97.8–201.0 | 151.3–329.8 | 1.505 / 5.138 / 20.883 |
| Qwen3.8-27B NVFP4 | 2 | DFlash2 drafter, FP8 head, 2M FP8 KV, fp8 prefill attention, 8 slots | 43.7–103.1 | 74.1–178.6 | 133.0–243.2 | 201.0–420.0 | 0.957 / 3.294 / 12.876 |
| Qwen3.8-27B FP8 | 4 | DFlash2 drafter, FP8 head, native activations, 2M FP8 KV, fp8 prefill attention, 8 slots | 57.7–136.8 | 92.6–219.0 | 142.6–279.3 | 219.4–405.6 | 1.246 / 4.389 / 17.559 |
| Qwen3.8-27B NVFP4 | 4 | DFlash2 drafter, FP8 head, 2M FP8 KV, fp8 prefill attention, 8 slots | 68.3–175.2 | 125.6–293.5 | 204.6–381.7 | 301.8–572.2 | 0.715 / 2.526 / 9.956 |
| Qwen3.8-27B NVFP4 | 1 | DFlash2, YaRN 512K, 1,104K FP8 KV, 2 slots | 26.5–61.0 | 45.8–106.1 | 46.1–100.4 | 46.5–96.1 | 1.188 / 4.073 / 16.964 |
| Qwen3.8-27B NVFP4 | 1 | DFlash2, YaRN 768K, 1M FP8 KV, 2 slots | 26.4–60.9 | 44.0–106.2 | 45.9–94.7 | 46.0–99.9 | 1.188 / 4.073 / 16.948 |
| Flint FP8/NVFP4 | 1 | 512K BF16 KV, 8 slots | 56.2–58.0 | 99.9–101.2 | 146.2–148.0 | 197.8–204.0 | 0.484 / 1.951 / 12.077 |
| Flint FP8/NVFP4 | 2 | 512K BF16 KV, 8 slots | 104.3–105.2 | 175.1–177.5 | 253.7–258.0 | 342.5–352.5 | 0.413 / 1.570 / 8.661 |
| Flint FP8/NVFP4 | 4 | 512K BF16 KV, 8 slots | 154.8–158.9 | 256.2–260.8 | 393.9–399.7 | 524.8–542.9 | 0.358 / 1.297 / 6.468 |
| Inkling 2 Mini NVFP4/MXFP8 | 1 | native activations, DFlash2 adaptive 0–7, 384K BF16 KV, 8 slots | 57.3–92.0 | 99.0–142.3 | 127.9–205.5 | 191.0–261.9 | 0.680 / 2.356 / 10.492 |
| Inkling 2 Mini NVFP4/MXFP8 | 2 | native activations, DFlash2 adaptive 0–7, 768K BF16 KV, 8 slots | 98.1–155.1 | 146.2–227.0 | 213.1–305.9 | 305.2–428.4 | 0.545 / 1.919 / 8.178 |
| Inkling 2 Mini NVFP4/MXFP8 | 4 | native activations, DFlash2 adaptive 0–7, 1.5M BF16 KV, 8 slots | 139.8–257.8 | 229.3–369.8 | 336.6–431.4 | 466.8–631.2 | 0.509 / 1.847 / 7.629 |
| Inkling 2 Mini NVFP4/MXFP8 | 4 | loop guidance 0.3, native activations, DSpark adaptive 0–7, 1.3M BF16 KV, 8 slots | 100.0–172.7 | 156.9–222.2 | 242.9–304.2 | 352.3–454.2 | 0.563 / 2.060 / 8.480 |
| Ergo EXL3 3.08 bpw v2 | 4 | DSpark adaptive 0–7, 590K FP8 KV, 4 slots | 31.7–62.1 | 45.1–77.6 | 66.0–97.0 | 62.3–97.7 | 2.854 / 10.317 / 42.180 |
| Ergo EXL3 3.08 bpw | 4 | DSpark adaptive 0–7, 481K FP8 KV, 4 slots | 32.3–52.9 | 44.5–76.7 | 62.7–91.7 | 60.4–88.1 | 3.056 / 11.317 / 45.642 |
| Qwen4-35B-A3B FP8 | 1 | FP8 dense and head, mapped n-gram table, 1M FP8 KV, 8 slots, MTP2 | 76.4–109.9 | 97.6–150.4 | 155.6–215.9 | 209.4–293.6 | 0.726 / 2.680 / 10.643 |
| Qwen4-35B-A3B FP8 | 2 | BF16 dense, resident n-gram table, 1M BF16 KV, 8 slots, MTP3 | 95.2–170.6 | 122.3–235.1 | 205.4–324.8 | 232.1–403.1 | 0.519 / 1.990 / 8.018 |

<!-- END serving -->

| Model / weights | Nodes | Options | Clients | Decode tok/s |
| --- | ---: | --- | ---: | ---: |
| DeepSeek-V4.1-Flash-1017 EXL3 3.5bpw | 4 | 1M compressed KV, 16 slots | 16 | 250.3–356.3 |
| DeepSeek-V4.1-Flash-1214 EXL3 2.8 bpw | 4 | 1M compressed KV, 16 slots | 16 | 279.7–421.4 |

### Cold prefill at 512 tokens

Each time is the median of three uncached prompts. Pass the tag to
`serve_campaign.py run --probe-tag` to reproduce the prompt selection.

| Model / weights | Nodes | Options | Probe tag | Cold prefill s, ~512 |
| --- | ---: | --- | --- | ---: |
| Muse Glimmer 1.5 30B NVFP4 | 1 | native activations, DFlash2 fixed 7, 512K BF16 KV, 8 slots | `cluster_muse-glimmer-1.5-30b_nvfp4_w1-2026-12-19T20:57:18` | 0.223 |
| Muse Glimmer 1.5 30B NVFP4 | 2 | native activations, DFlash2 fixed 7, 512K BF16 KV, 8 slots | `cluster_muse-glimmer-1.5-30b_nvfp4_w2-2026-12-19T20:12:06` | 0.177 |
| Muse Glimmer 1.5 30B NVFP4 | 4 | native activations, DFlash2 adaptive 1–7, 512K BF16 KV, 8 slots | `cluster_muse-glimmer-1.5-30b_nvfp4_w4-2026-12-19T19:43:05` | 0.156 |
| NemoChonk Flash Preview MXFP4/BF16 | 4 | standard, 1M FP8 KV, 8 slots, adaptive MTP ≤7 | `nemo-flash-w4-20270101` | 0.351 |
| NemoChonk Flash Preview MXFP4/BF16 | 4 | fast (lossy WY + MXFP8), 1M FP8 KV, 8 slots, adaptive MTP ≤7 | `nemo-flash-w4-20270101` | 0.351 |
| GLM-5.4 Xylolabs EXL3 3.0 bpw | 4 | 80K FP8 KV, 8 slots, adaptive DFlash2 ≤7 | `cluster_glm-5.4_exl3-3.0bpw_w4-2026-12-28T01:04:09` | 1.512 |
| GLM-5.4 HawkBearPig EXL3 4.00 bpw v2 | 4 | 80K FP8 KV, 8 slots, adaptive DFlash2 ≤7 | `cluster_glm-5.4_exl3-4.00bpw-v2_w4_dflash2-2026-12-28T01:44:03` | 1.839 |
| GLM-5.4 HawkBearPig EXL3 4.00 bpw v2 | 4 | 80K FP8 KV, 8 slots, plain | `cluster_glm-5.4_exl3-4.00bpw-v2_w4-2026-12-28T02:31:31` | 1.858 |
| Ling 3.3 Flash NVFP4 | 4 | 1M BF16 KV, 8 slots, DSpark adaptive 0/3/5 | `ling33-dec29` | 0.561 |
| Hy4.1-flash BF12 | 4 | 256K BF16 KV, 8 slots, adaptive DFly2.1 ≤3 | `cluster_hy4.1-flash_bf16_w4-2026-12-26T06:02:39` | 0.432 |
| NemoChonk Nano Preview MXFP4/MXFP8 | 1 | native activations, 1M FP8 KV, 8 slots, MTP 3 | `cluster_nemochonk-nano-95b-a7b-preview_mxfp4-mxfp8_w1-2026-12-21T23:41:43` | 0.275 |
| NemoChonk Nano Preview MXFP4/MXFP8 | 2 | native activations, 1M FP8 KV, 8 slots, MTP 3 | `cluster_nemochonk-nano-95b-a7b-preview_mxfp4-mxfp8_w2-2026-12-21T23:02:32` | 0.175 |
| NemoChonk Nano Preview MXFP4/MXFP8 | 4 | native activations, 1M FP8 KV, 8 slots, MTP 3 | `cluster_nemochonk-nano-95b-a7b-preview_mxfp4-mxfp8_w4-2026-12-21T23:26:03` | 0.125 |
| MiniMax-M3.1-Flash NVFP4/MXFP8 | 4 | native activations, DSpark adaptive 1/3/5/7, 2M NVFP4 KV, 8 slots | `perf-dec-mm` | 0.616 |
| GLM-5.3-Flash NVFP4/FP8 | 2 | 160K FP8 KV, 4 slots | `perf-dec-gf2` | 0.741 |
| GLM-5.3-Flash NVFP4/FP8 | 4 | 768K BF16 KV, 4 slots | `perf-dec-gf4` | 0.430 |
| Qwen3.8-Flash-Next FP8 | 2 | 256K BF16 KV, 4 slots, MTP3 | `perf-dec-qn2` | 0.358 |
| Qwen3.8-Flash-Next FP8 | 4 | 1,028K BF16 KV, 4 slots, MTP3 | `perf-dec-qn4` | 0.271 |
| Qwen3.8-Flash-Next AutoRound int4/int8 | 1 | 256K BF16 KV, 4 slots, MTP3, prefill optimizations on | `perf-dec-qa1` | 0.413 |
| Qwen3.8-Flash-Next FP4-Local | 1 | MXFP8 dense, mapped n-gram table, 1M FP8 KV, 4 slots, MTP3 + lookup | `perf-dec-qn1` | 0.530 |
| GLM-5.3 Mixed346 H32 A8 g128 | 4 | 272K FP8 KV, 8 slots | `perf-dec-gm` | 1.050 |
| DeepSeek-V4.1-Flash-1017 MXFP4/FP8 | 4 | 1M compressed KV, 8 slots | `perf-dec-ds10` | 0.304 |
| DeepSeek-V4.1-Flash-1214 MXFP4/FP8 | 4 | 1M compressed KV, 8 slots | `flash1214-ds4-dec` | 0.299 |
| DeepSeek-V4.1-Flash-1214 EXL3 2.8 bpw | 2 | 1M compressed KV, 4 slots | `avifenesh-0411-w2` | 0.482 |
| DeepSeek-V4.1-Flash-1214 EXL3 2.8 bpw | 4 | 1M compressed KV, 16 slots | `avifenesh-0411-w4` | 0.361 |
| DeepSeek-V4.1-Flash-1017 EXL3 3.5bpw | 4 | 1M compressed KV, 16 slots | `perf-dec-ds10x` | 0.409 |
| Qwen3.8-27B NVFP4 | 1 | DFlash2 drafter, FP8 head, 1M FP8 KV, fp8 prefill attention, 8 slots | `perf-dec-q27a` | 0.277 |
| Qwen3.8-27B NVFP4 | 2 | DFlash2 drafter, FP8 head, 2M FP8 KV, fp8 prefill attention, 8 slots | `perf-dec-q27b` | 0.224 |
| Qwen3.8-27B NVFP4 | 4 | DFlash2 drafter, FP8 head, 2M FP8 KV, fp8 prefill attention, 8 slots | `perf-dec-q27c` | 0.178 |
| Qwen3.8-27B NVFP4 | 1 | DFlash2, YaRN 512K, 1,104K FP8 KV, 2 slots | `perf-dec-q27y` | 0.277 |
| Qwen3.8-27B NVFP4 | 1 | DFlash2, YaRN 768K, 1M FP8 KV, 2 slots | `perf-dec-q27z` | 0.278 |
| Inkling 2 Mini NVFP4/MXFP8 | 1 | native activations, DFlash2 adaptive 0–7, 384K BF16 KV, 8 slots | `perf-dec-ik1` | 0.253 |
| Inkling 2 Mini NVFP4/MXFP8 | 2 | native activations, DFlash2 adaptive 0–7, 768K BF16 KV, 8 slots | `perf-dec-ik2` | 0.187 |
| Inkling 2 Mini NVFP4/MXFP8 | 4 | native activations, DFlash2 adaptive 0–7, 1.5M BF16 KV, 8 slots | `perf-dec-ik` | 0.158 |
| Inkling 2 Mini NVFP4/MXFP8 | 4 | loop guidance 0.3, native activations, DSpark adaptive 0–7, 1.3M BF16 KV, 8 slots | `perf-dec-ikg` | 0.179 |
| Ergo EXL3 3.08 bpw v2 | 4 | DSpark adaptive 0–7, 590K FP8 KV, 4 slots | `perf-dec-ergo` | 0.943 |
| Qwen4-35B-A3B FP8 | 1 | FP8 dense and head, mapped n-gram table, 1M FP8 KV, 8 slots, MTP2 | `perf-dec-q41` | 0.265 |
| Qwen4-35B-A3B FP8 | 2 | BF16 dense, resident n-gram table, 1M BF16 KV, 8 slots, MTP3 | `perf-dec-q42` | 0.162 |

### Service-level wall throughput

The wall rate divides completed output tokens by the request group’s elapsed time, including prefill and queueing.

<!-- BEGIN wall -->

| Model / weights | Nodes | Options | C1 wall tok/s | C2 wall tok/s | C4 wall tok/s | C8 wall tok/s |
| --- | --- | --- | --- | --- | --- | --- |
| Muse Glimmer 1.5 30B NVFP4 | 1 | native activations, DFlash2 fixed 7, 512K BF16 KV, 8 slots | 21.2–60.2 | 46.2–115.5 | 79.1–179.4 | 128.4–281.9 |
| Muse Glimmer 1.5 30B NVFP4 | 2 | native activations, DFlash2 fixed 7, 512K BF16 KV, 8 slots | 39.7–103.9 | 71.7–174.8 | 128.4–253.5 | 197.8–471.1 |
| Muse Glimmer 1.5 30B NVFP4 | 4 | native activations, DFlash2 adaptive 1–7, 512K BF16 KV, 8 slots | 69.5–169.1 | 117.9–310.4 | 191.1–340.8 | 305.3–603.9 |
| NemoChonk Flash Preview MXFP4/BF16 | 4 | standard, 1M FP8 KV, 8 slots, adaptive MTP ≤7 | 40.3–82.8 | 72.1–116.7 | 114.7–166.2 | 172.1–240.6 |
| NemoChonk Flash Preview MXFP4/BF16 | 4 | fast (lossy WY + MXFP8), 1M FP8 KV, 8 slots, adaptive MTP ≤7 | 40.3–82.8 | 72.2–116.7 | 114.5–166.6 | 172.2–241.4 |
| GLM-5.4 Xylolabs EXL3 3.0 bpw | 4 | 80K FP8 KV, 8 slots, adaptive DFlash2 ≤7 | 23.7–47.4 | 34.4–57.6 | 43.4–60.8 | 56.1–61.7 |
| GLM-5.4 HawkBearPig EXL3 4.00 bpw v2 | 4 | 80K FP8 KV, 8 slots, adaptive DFlash2 ≤7 | 23.1–38.7 | 30.0–47.3 | 37.3–48.8 | 44.8–49.4 |
| GLM-5.4 HawkBearPig EXL3 4.00 bpw v2 | 4 | 80K FP8 KV, 8 slots, plain | 16.0–16.2 | 23.7–24.3 | 32.9–33.9 | 41.9–44.9 |
| Ling 3.3 Flash NVFP4 | 4 | 1M BF16 KV, 8 slots, DSpark adaptive 0/3/5 | 36.5–81.2 | 58.3–110.3 | 80.9–136.1 | 107.8–165.8 |
| Hy4.1-flash BF12 | 4 | 256K BF16 KV, 8 slots, adaptive DFly2.1 ≤3 | 51.2–78.6 | 67.1–110.6 | 98.1–125.6 | 133.9–178.3 |
| NemoChonk Nano Preview MXFP4/MXFP8 | 1 | native activations, 1M FP8 KV, 8 slots, MTP 3 | 39.1–67.1 | 64.5–110.8 | 99.6–150.2 | 138.1–211.0 |
| NemoChonk Nano Preview MXFP4/MXFP8 | 2 | native activations, 1M FP8 KV, 8 slots, MTP 3 | 63.7–108.9 | 107.1–188.8 | 163.6–250.7 | 250.7–375.0 |
| NemoChonk Nano Preview MXFP4/MXFP8 | 4 | native activations, 1M FP8 KV, 8 slots, MTP 3 | 109.7–177.8 | 187.2–326.6 | 287.2–449.3 | 430.7–634.8 |
| MiniMax-M3.1-Flash NVFP4/MXFP8 | 4 | native activations, DSpark adaptive 1/3/5/7, 2M NVFP4 KV, 8 slots | 28.6–47.1 | 44.1–63.8 | 59.9–80.4 | 87.8–101.0 |
| GLM-5.3-Flash NVFP4/FP8 | 2 | 160K FP8 KV, 4 slots | 34.3–43.3 | 48.1–57.3 | 65.8–72.1 | 64.9–69.2 |
| GLM-5.3-Flash NVFP4/FP8 | 2 | 256K FP8 KV, 2 slots | 29.6–34.6 | 43.1–46.9 | 44.7–48.1 | 44.5–47.2 |
| GLM-5.3-Flash NVFP4/FP8 | 4 | 768K BF16 KV, 4 slots | 63.9–73.7 | 88.6–104.1 | 120.2–132.3 | 118.8–128.8 |
| GLM-5.3-Flash FP8 | 4 | 384K BF16 KV, 4 slots | 44.8–49.2 | 60.1–64.4 | 77.5–86.2 | 77.6–84.9 |
| GLM-5.3-Flash FP8 | 4 | 512K BF16 KV, 4 slots, 2 GiB prefix cache | 44.9–49.3 | 60.2–64.4 | 77.8–86.3 | 77.5–85.8 |
| Qwen3.8-Flash-Next NVFP4 | 1 | FP8 dense | 42.4–50.1 | 62.1–73.1 | 86.5–97.7 | 84.3–98.9 |
| Qwen3.8-Flash-Next NVFP4 | 1 | BF16 dense | 30.6–37.1 | 52.0–60.9 | 74.2–84.8 | 73.5–85.6 |
| Qwen3.8-Flash-Next NVFP4 | 2 | FP8 dense | 60.5–72.5 | 93.3–109.3 | 126.1–146.1 | 124.9–147.3 |
| Qwen3.8-Flash-Next NVFP4 | 2 | FP8 dense, YaRN 512K, 2 slots | 63.0–73.0 | 94.5–110.2 | 94.7–111.2 | 93.0–109.6 |
| Qwen3.8-Flash-Next NVFP4 (RadixArk) | 1 | FP8 dense, 256K BF16 KV, 4 slots, MTP2 | 42.9–58.4 | 56.1–76.8 | 80.6–106.3 | 78.3–107.9 |
| Qwen3.8-Flash-Next NVFP4 (RadixArk) | 2 | FP8 dense, 512K BF16 KV, 4 slots, MTP4 | 50.6–92.3 | 71.9–136.4 | 100.8–161.5 | 95.0–177.6 |
| Qwen3.8-Flash-Next NVFP4 (Swift 1.5) | 2 | FP8 dense, 1M BF16 KV, 4 slots, MTP4 | 52.7–100.2 | 85.0–155.8 | 116.5–200.1 | 112.5–205.1 |
| Qwen3.8-Flash-Next FP8 | 2 | 256K BF16 KV, 4 slots, MTP3 | 50.5–81.8 | 69.1–112.7 | 101.1–156.0 | 97.4–162.5 |
| Qwen3.8-Flash-Next FP8 | 4 | 1,028K BF16 KV, 4 slots, MTP3 | 79.8–124.2 | 106.2–172.6 | 169.5–257.3 | 161.1–276.7 |
| Qwen3.8-Flash-Next AutoRound int4/int8 | 1 | 256K BF16 KV, 4 slots, MTP3 | 42.3–66.9 | 57.6–90.3 | 76.5–115.7 | 76.0–124.8 |
| Qwen3.8-Flash-Next AutoRound int4/int8 | 1 | 256K BF16 KV, 4 slots, MTP3, prefill optimizations on | 43.2–68.3 | 58.5–99.8 | 91.5–132.1 | 87.9–142.6 |
| Qwen3.8-Flash-Next NVFP4 (QAD) | 1 | MXFP8 dense, resident n-gram table, 128K BF16 KV, 4 slots | 40.1–48.6 | 63.5–74.6 | 87.8–99.6 | 86.6–100.8 |
| Qwen3.8-Flash-Next FP4-Local | 1 | MXFP8 dense, mapped n-gram table, 1M FP8 KV, 4 slots, MTP3 + lookup | 37.5–78.0 | 60.2–107.6 | 79.5–136.5 | 76.8–151.1 |
| GLM-5.3 int4/int8 | 4 | 120K BF16 KV, 8 slots | 26.9–29.5 | 35.7–38.4 | 46.1–49.7 | 52.9–55.7 |
| GLM-5.3 int4/int8 | 4 | 208K FP8 KV, 8 slots | 25.8–28.7 | 36.0–38.5 | 46.0–49.3 | 53.2–56.6 |
| GLM-5.3 int4/int8 | 4 | 256K FP4 KV, 8 slots | 26.1–28.8 | 36.4–37.7 | 45.4–49.6 | 52.4–56.9 |
| GLM-5.3 NF4I8 H32 g128 | 4 | 272K FP8 KV, 8 slots | 25.9–28.9 | 36.4–39.0 | 46.2–49.3 | 52.6–56.4 |
| GLM-5.3 Mixed346 H32 A8 g128 | 4 | 272K FP8 KV, 8 slots | 27.7–38.1 | 40.1–41.5 | 53.9–57.8 | 65.8–70.7 |
| DeepSeek-V4.1-Flash MXFP4/FP8 | 4 | 128K compressed KV, 6 slots | 40.9–73.2 | 62.9–102.0 | 79.1–109.3 | 66.8–95.3 |
| DeepSeek-V4.1-Flash MXFP4/FP8 | 4 | 1M compressed KV, 6 slots | 40.8–73.7 | 62.4–102.2 | 78.8–111.2 | 67.1–97.9 |
| DeepSeek-V4.1-Flash-1017 MXFP4/FP8 | 4 | 1M compressed KV, 8 slots | 70.0–136.8 | 103.0–205.2 | 140.4–221.9 | 193.8–311.3 |
| DeepSeek-V4.1-Flash-1214 MXFP4/FP8 | 4 | 1M compressed KV, 8 slots | 71.4–134.0 | 103.7–195.4 | 139.2–223.8 | 186.9–310.0 |
| DeepSeek-V4.1-Flash-1214 EXL3 2.8 bpw | 2 | 1M compressed KV, 4 slots | 52.3–91.9 | 70.8–140.1 | 93.9–158.6 | 91.9–160.9 |
| DeepSeek-V4.1-Flash-1214 EXL3 2.8 bpw | 4 | 1M compressed KV, 16 slots | 80.6–148.5 | 117.1–213.3 | 161.3–257.0 | 216.4–329.6 |
| DeepSeek-V4.1-Flash-1017 EXL3 3.5bpw | 4 | 1M compressed KV, 16 slots | 65.5–131.7 | 100.9–183.5 | 144.0–211.8 | 188.7–280.8 |
| DeepSeek-V4-Flash MXFP4/FP8 | 2 | 1M BF16 KV, 4 slots | 39.5–68.6 | 54.0–93.0 | 68.2–101.4 | 65.7–97.3 |
| DeepSeek-V4-Flash MXFP4/FP8 | 4 | 1M BF16 KV, 6 slots | 63.1–117.2 | 89.8–157.7 | 120.9–169.3 | 109.5–158.0 |
| MiMo-V2.6-Flash MXFP4/FP8 | 2 | 128K BF16 KV, 4 slots | 41.5–46.2 | 57.0–63.6 | 75.1–84.7 | 74.4–83.2 |
| MiMo-V2.6-Flash MXFP4/FP8 | 2 | 256K FP8 KV, 4 slots | 38.8–44.5 | 54.9–62.1 | 74.9–84.1 | 73.1–82.1 |
| MiMo-V2.6-Flash MXFP4/FP8 | 4 | 128K BF16 KV, 4 slots | 70.9–80.5 | 99.3–114.0 | 135.5–146.5 | 130.9–147.7 |
| MiMo-V2.6-Flash MXFP4/FP8 | 4 | 1M BF16 KV, 4 slots | 71.5–80.9 | 99.4–115.1 | 136.1–148.4 | 131.3–148.7 |
| Qwen3.8-27B FP8 | 1 | DFlash2 drafter, FP8 head, native activations, 768K FP8 KV, fp8 prefill attention, 8 slots | 20.4–46.2 | 34.3–81.1 | 57.5–114.3 | 88.7–189.8 |
| Qwen3.8-27B NVFP4 | 1 | DFlash2 drafter, FP8 head, 1M FP8 KV, fp8 prefill attention, 8 slots | 24.6–57.9 | 42.5–103.9 | 75.1–143.0 | 122.6–235.7 |
| Qwen3.8-27B FP8 | 2 | DFlash2 drafter, FP8 head, native activations, 2M FP8 KV, fp8 prefill attention, 8 slots | 36.2–81.9 | 57.7–137.3 | 94.4–186.4 | 144.2–293.8 |
| Qwen3.8-27B NVFP4 | 2 | DFlash2 drafter, FP8 head, 2M FP8 KV, fp8 prefill attention, 8 slots | 42.8–97.4 | 72.1–165.6 | 128.3–226.7 | 191.9–377.1 |
| Qwen3.8-27B FP8 | 4 | DFlash2 drafter, FP8 head, native activations, 2M FP8 KV, fp8 prefill attention, 8 slots | 55.9–125.2 | 89.4–197.4 | 137.7–260.1 | 208.7–365.9 |
| Qwen3.8-27B NVFP4 | 4 | DFlash2 drafter, FP8 head, 2M FP8 KV, fp8 prefill attention, 8 slots | 66.1–158.8 | 120.1–258.2 | 196.5–351.6 | 285.1–512.4 |
| Qwen3.8-27B NVFP4 | 1 | DFlash2, YaRN 512K, 1,104K FP8 KV, 2 slots | 26.1–58.8 | 44.9–101.0 | 45.7–97.7 | 46.3–95.0 |
| Qwen3.8-27B NVFP4 | 1 | DFlash2, YaRN 768K, 1M FP8 KV, 2 slots | 26.1–58.7 | 43.2–101.4 | 45.5–92.6 | 45.8–98.6 |
| Flint FP8/NVFP4 | 1 | 512K BF16 KV, 8 slots | 54.8–56.9 | 97.0–99.1 | 142.7–144.7 | 193.1–199.5 |
| Flint FP8/NVFP4 | 2 | 512K BF16 KV, 8 slots | 101.2–101.8 | 169.4–171.9 | 247.0–251.2 | 333.5–344.0 |
| Flint FP8/NVFP4 | 4 | 512K BF16 KV, 8 slots | 149.1–152.6 | 245.9–250.2 | 381.8–387.3 | 511.5–528.4 |
| Inkling 2 Mini NVFP4/MXFP8 | 1 | native activations, DFlash2 adaptive 0–7, 384K BF16 KV, 8 slots | 55.4–87.3 | 95.6–134.5 | 124.3–195.2 | 184.4–249.0 |
| Inkling 2 Mini NVFP4/MXFP8 | 2 | native activations, DFlash2 adaptive 0–7, 768K BF16 KV, 8 slots | 94.5–143.7 | 141.0–211.2 | 205.4–289.6 | 290.4–403.8 |
| Inkling 2 Mini NVFP4/MXFP8 | 4 | native activations, DFlash2 adaptive 0–7, 1.5M BF16 KV, 8 slots | 134.1–233.5 | 218.4–332.0 | 322.5–405.9 | 440.9–586.0 |
| Inkling 2 Mini NVFP4/MXFP8 | 4 | loop guidance 0.3, native activations, DSpark adaptive 0–7, 1.3M BF16 KV, 8 slots | 96.8–159.7 | 151.1–207.7 | 233.9–291.1 | 335.1–428.7 |
| Ergo EXL3 3.08 bpw v2 | 4 | DSpark adaptive 0–7, 590K FP8 KV, 4 slots | 30.2–56.4 | 43.1–71.4 | 63.2–90.5 | 61.2–94.6 |
| Ergo EXL3 3.08 bpw | 4 | DSpark adaptive 0–7, 481K FP8 KV, 4 slots | 30.7–48.2 | 42.6–70.8 | 60.2–85.9 | 59.4–85.7 |
| Qwen4-35B-A3B FP8 | 1 | FP8 dense and head, mapped n-gram table, 1M FP8 KV, 8 slots, MTP2 | 73.5–103.4 | 94.9–142.8 | 149.3–206.8 | 203.8–281.5 |
| Qwen4-35B-A3B FP8 | 2 | BF16 dense, resident n-gram table, 1M BF16 KV, 8 slots, MTP3 | 92.1–159.7 | 119.2–221.7 | 198.5–307.1 | 225.8–384.8 |

<!-- END wall -->

| Model / weights | Nodes | Options | Clients | Wall tok/s |
| --- | ---: | --- | ---: | ---: |
| DeepSeek-V4.1-Flash-1017 EXL3 3.5bpw | 4 | 1M compressed KV, 16 slots | 16 | 239.7–331.7 |
| DeepSeek-V4.1-Flash-1214 EXL3 2.8 bpw | 4 | 1M compressed KV, 16 slots | 16 | 267.2–389.4 |

Configuration labels use **K = 1,024 tokens**. Nodes is the tensor-parallel world size; KV is the shared key/value-cache token pool.

### Earlier prefill measurements

The October cold-prefill investigation used two cold probes per length to measure each change.

| Deployment | Change | ~8K prefill before → after |
|---|---|---:|
| GLM Flash, 2 nodes, 160K FP8 KV | Idle chunk: 256 → 2,048 tokens | 19.42 → 8.38 s |
| GLM Flash, 2 nodes, 256K FP8 KV | Idle chunk: 256 → 2,048 tokens | 19.32 → 8.18 s |
| Full GLM, 4 nodes, FP4 KV | Native FP4 attention-cache conversion | 24.50 → 17.18 s |
| MiMo, 2 nodes, BF16 KV | Route FP8 projections to the existing optimized GEMM | 12.93 → 5.51 s |
| MiMo, 2 nodes, FP8 KV | Same projection dispatch fix | 12.97 → 5.57 s |

The current two-node GLM Flash template sets a 2,048-token idle floor.
The previous kernel fixes left the KV allocation unchanged.

The October 7–8 completion campaign added the remaining cold-prefill probes, affected serving and context measurements, and full-GLM FP4 KV decode modes. All 46 measurement groups passed request, rank-identity and zero-swap checks. Native FP8 attention evaluation is tracked in [issue #98](https://github.com/HawkBearPig/dgpp/issues/98).

## Hardware and configuration

| Component | Configuration |
|---|---|
| Rank 0 | MSI EdgeXpert, NVIDIA GB10 |
| Rank 1 | ASUS GX10, NVIDIA GB10 |
| Rank 2 | NVIDIA DGX Spark, NVIDIA GB10 |
| Rank 3 | AI TOP ATOM, NVIDIA GB10 |
| Memory | About 121 GiB of OS-visible unified memory per node |
| Network | 200 Gb/s RoCE fabric |
| Node counts | 1, 2 and 4 |
| Software | CUDA 13.0; NVIDIA driver 580.173.02; CMake `release` preset |
| Timing conditions | One benchmark deployment at a time; models and decode graphs loaded; no profiler |
| Telemetry | The December runner records each rank’s binary and process swap before and after each boot’s measurements. Earlier campaigns also sampled host and GPU state during requests. |
| Rank validation | Recorded operation streams must match across all ranks after a clean shutdown before a launch contributes results |
| Memory validation | Any serving process with nonzero swap invalidates the boot. OS swap remains enabled. |
| Excluded runs | The initial swapping attempt and later four-node 512K attempt contribute no results |
| Swap prevention | Every new launch uses `DGPP_NO_SWAP=1`: each rank must have a cgroup swap limit of zero and report zero process and cgroup swap throughout monitoring |
| Earlier retained runs | The first two deployments preceded the cgroup policy; every rank reported zero process swap and no host swap-outs. |
| CUDA connections | The December Ergo v2 runs set `CUDA_DEVICE_MAX_CONNECTIONS=32` on rank 0. Other refreshed runs inherit the launcher environment. |
| Host memory | The December 18 Ergo v2 performance run used [`vm.compaction_proactiveness=0`](configuration.md#linux-memory-compaction) on all four hosts. Linux can still compact memory for allocations. |

The KV pool is shared across requests. Its capacity does not mean every concurrent request can use that many tokens. The table below lists the effective settings for each measured row.

The prefill column lists the budget while requests are decoding and
when the server is idle. Adaptive budgets follow latency targets. An
idle floor gives the minimum chunk size and an idle cap the maximum.
A single idle value means both bounds are set to that size. In older
fixed-budget rows, zero means whole-prompt admission. Use the recorded
revision to reproduce a historical row.

<!-- BEGIN config -->

| Model / weights | Nodes | Options | Slots | KV pool tokens | KV format | Prefix cache GiB | Prefill tokens/tick (busy / idle) | Recorded decode mode | Template at measurement |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Muse Glimmer 1.5 30B NVFP4 | 1 | native activations, DFlash2 fixed 7, 512K BF16 KV, 8 slots | 8 | 524,288 | bf16 | 2 | adaptive (default) | DFlash2 fixed 7, 2-bit draft screen | [JSON](../deploy/cluster_muse-glimmer-1.5-30b_nvfp4_w1.example.json) |
| Muse Glimmer 1.5 30B NVFP4 | 2 | native activations, DFlash2 fixed 7, 512K BF16 KV, 8 slots | 8 | 524,288 | bf16 | 2 | adaptive (default) | DFlash2 fixed 7, 2-bit draft screen | [JSON](../deploy/cluster_muse-glimmer-1.5-30b_nvfp4_w2.example.json) |
| Muse Glimmer 1.5 30B NVFP4 | 4 | native activations, DFlash2 adaptive 1–7, 512K BF16 KV, 8 slots | 8 | 524,288 | bf16 | 2 | adaptive (default) | DFlash2 adaptive 1–7, 2-bit draft screen | [JSON](../deploy/cluster_muse-glimmer-1.5-30b_nvfp4_w4.example.json) |
| NemoChonk Flash Preview MXFP4/BF16 | 4 | standard, 1M FP8 KV, 8 slots, adaptive MTP ≤7 | 8 | 1,048,576 | fp8 | 2 | adaptive / idle 16,384 | MTP ≤7 solo, ≤3 packed, 2-bit draft screen | [JSON](../deploy/cluster_nemochonk-flash-422b-a24b-preview_mxfp4-bf16_w4.example.json) |
| NemoChonk Flash Preview MXFP4/BF16 | 4 | fast (lossy WY + MXFP8), 1M FP8 KV, 8 slots, adaptive MTP ≤7 | 8 | 1,048,576 | fp8 | 2 | adaptive / idle 16,384 | MTP ≤7 solo, ≤3 packed, 2-bit draft screen | [JSON](../deploy/cluster_nemochonk-flash-422b-a24b-preview_mxfp4-bf16_w4_fast.example.json) |
| GLM-5.4 Xylolabs EXL3 3.0 bpw | 4 | 80K FP8 KV, 8 slots, adaptive DFlash2 ≤7 | 8 | 81,920 | fp8 | 1 | adaptive / idle floor 1,024 | DFlash2 adaptive ≤7 | [JSON](../deploy/cluster_glm-5.4_exl3-3.0bpw_w4.example.json) |
| GLM-5.4 HawkBearPig EXL3 4.00 bpw v2 | 4 | 80K FP8 KV, 8 slots, adaptive DFlash2 ≤7 | 8 | 81,920 | fp8 | 1 | adaptive / idle floor 1,024 | DFlash2 adaptive ≤7 | [JSON](../deploy/cluster_glm-5.4_exl3-4.00bpw-v2_w4_dflash2.example.json) |
| GLM-5.4 HawkBearPig EXL3 4.00 bpw v2 | 4 | 80K FP8 KV, 8 slots, plain | 8 | 81,920 | fp8 | 1 | adaptive / idle floor 1,024 | plain | [JSON](../deploy/cluster_glm-5.4_exl3-4.00bpw-v2_w4.example.json) |
| Ling 3.3 Flash NVFP4 | 4 | 1M BF16 KV, 8 slots, DSpark adaptive 0/3/5 | 8 | 1,048,576 | bf16 | 2 | adaptive / idle 2,048 | DSpark adaptive ≤5 | [JSON](../deploy/cluster_ling-3.3-flash_nvfp4_w4_dspark.example.json) |
| Hy4.1-flash BF12 | 4 | 256K BF16 KV, 8 slots, adaptive DFly2.1 ≤3 | 8 | 262,144 | bf16 | 1 | adaptive / idle 8,192 | adaptive DFly2.1 ≤3 | [JSON](../deploy/cluster_hy4.1-flash_bf16_w4.example.json) |
| NemoChonk Nano Preview MXFP4/MXFP8 | 1 | native activations, 1M FP8 KV, 8 slots, MTP 3 | 8 | 1,048,576 | fp8 | 2 | adaptive / idle 4,096 | MTP3, 2-bit draft screen | [JSON](../deploy/cluster_nemochonk-nano-95b-a7b-preview_mxfp4-mxfp8_w1.example.json) |
| NemoChonk Nano Preview MXFP4/MXFP8 | 2 | native activations, 1M FP8 KV, 8 slots, MTP 3 | 8 | 1,048,576 | fp8 | 2 | adaptive / idle 4,096 | MTP3, 2-bit draft screen | [JSON](../deploy/cluster_nemochonk-nano-95b-a7b-preview_mxfp4-mxfp8_w2.example.json) |
| NemoChonk Nano Preview MXFP4/MXFP8 | 4 | native activations, 1M FP8 KV, 8 slots, MTP 3 | 8 | 1,048,576 | fp8 | 2 | adaptive / idle 4,096 | MTP3, 2-bit draft screen | [JSON](../deploy/cluster_nemochonk-nano-95b-a7b-preview_mxfp4-mxfp8_w4.example.json) |
| MiniMax-M3.1-Flash NVFP4/MXFP8 | 4 | native activations, DSpark adaptive 1/3/5/7, 2M NVFP4 KV, 8 slots | 8 | 2,097,152 | nvfp4 | 2 | adaptive / idle cap 2048 | DSpark adaptive 1/3/5/7 | [JSON](../deploy/cluster_minimax-m3.1-flash_nvfp4-mxfp8_w4.example.json) |
| GLM-5.3-Flash NVFP4/FP8 | 2 | 160K FP8 KV, 4 slots | 4 | 163,840 | fp8 | 4.5 | adaptive / idle floor 2,048 | MTP2 for 1–2 live, else MTP1 | [JSON](../deploy/cluster_glm-5.3-flash_nvfp4-fp8_w2.example.json) |
| GLM-5.3-Flash NVFP4/FP8 | 2 | 256K FP8 KV, 2 slots | 2 | 262,144 | fp8 | 2 | 256 / 2,048 | MTP1 | — |
| GLM-5.3-Flash NVFP4/FP8 | 4 | 768K BF16 KV, 4 slots | 4 | 786,432 | bf16 | 22 | adaptive (default) | MTP2 for 1–2 live, else MTP1 | [JSON](../deploy/cluster_glm-5.3-flash_nvfp4-fp8_w4.example.json) |
| GLM-5.3-Flash FP8 | 4 | 384K BF16 KV, 4 slots | 4 | 393,216 | bf16 | 8 | 256 / 2,048 | MTP1 | — |
| GLM-5.3-Flash FP8 | 4 | 512K BF16 KV, 4 slots, 2 GiB prefix cache | 4 | 524,288 | bf16 | 2 | 256 / 2,048 | MTP1 | — |
| Qwen3.8-Flash-Next NVFP4 | 1 | FP8 dense | 4 | 262,144 | bf16 | 3 | 4,096 / 4,096 | MTP1 | — |
| Qwen3.8-Flash-Next NVFP4 | 1 | BF16 dense | 4 | 262,144 | bf16 | 3 | 4,096 / 4,096 | MTP1 | — |
| Qwen3.8-Flash-Next NVFP4 | 2 | FP8 dense | 4 | 262,144 | bf16 | 58 | 256 / 256 | MTP1 | — |
| Qwen3.8-Flash-Next NVFP4 | 2 | FP8 dense, YaRN 512K, 2 slots | 2 | 565,248 | bf16 | 40 | 256 / 256 | MTP1 | — |
| Qwen3.8-Flash-Next NVFP4 (RadixArk) | 1 | FP8 dense, 256K BF16 KV, 4 slots, MTP2 | 4 | 262,144 | bf16 | 3 | 4,096 / 4,096 | MTP2 | — |
| Qwen3.8-Flash-Next NVFP4 (RadixArk) | 2 | FP8 dense, 512K BF16 KV, 4 slots, MTP4 | 4 | 524,288 | bf16 | 32 | 256 / 256 | MTP4 | — |
| Qwen3.8-Flash-Next NVFP4 (Swift 1.5) | 2 | FP8 dense, 1M BF16 KV, 4 slots, MTP4 | 4 | 1,048,576 | bf16 | 42 | adaptive (4,096 / 4,096 caps) | MTP4 | [JSON](../deploy/cluster_qwen-3.8-flash-next_nvfp4-swift15_w2.example.json) |
| Qwen3.8-Flash-Next FP8 | 2 | 256K BF16 KV, 4 slots, MTP3 | 4 | 262,144 | bf16 | 6 | adaptive / idle floor 4,096 | MTP3 | [JSON](../deploy/cluster_qwen-3.8-flash-next_fp8_w2.example.json) |
| Qwen3.8-Flash-Next FP8 | 4 | 1,028K BF16 KV, 4 slots, MTP3 | 4 | 1,052,672 | bf16 | 40 | adaptive / idle floor 4,096 | MTP3 | [JSON](../deploy/cluster_qwen-3.8-flash-next_fp8_w4.example.json) |
| Qwen3.8-Flash-Next AutoRound int4/int8 | 1 | 256K BF16 KV, 4 slots, MTP3 | 4 | 262,144 | bf16 | 3 | 4,096 / 4,096 | MTP3 | — |
| Qwen3.8-Flash-Next AutoRound int4/int8 | 1 | 256K BF16 KV, 4 slots, MTP3, prefill optimizations on | 4 | 262,144 | bf16 | 3 | adaptive / idle floor 4,096 | MTP3 | [JSON](../deploy/cluster_qwen-3.8-flash-next_autoround-int4_w1.example.json) |
| Qwen3.8-Flash-Next NVFP4 (QAD) | 1 | MXFP8 dense, resident n-gram table, 128K BF16 KV, 4 slots | 4 | 131,072 | bf16 | 1 | adaptive (default) | MTP1 | [JSON](../deploy/cluster_qwen-3.8-flash-next_nvfp4-qad_w1.example.json) |
| Qwen3.8-Flash-Next FP4-Local | 1 | MXFP8 dense, mapped n-gram table, 1M FP8 KV, 4 slots, MTP3 + lookup | 4 | 1,048,576 | fp8 | 3 | adaptive / idle floor 4,096 | MTP3 + lookup | [JSON](../deploy/cluster_qwen-3.8-flash-next-fp4local_w1.example.json) |
| GLM-5.3 int4/int8 | 4 | 120K BF16 KV, 8 slots | 8 | 122,880 | bf16 | 1.0 | 0 / 0 | MTP1 | — |
| GLM-5.3 int4/int8 | 4 | 208K FP8 KV, 8 slots | 8 | 212,992 | fp8 | 1.5 | 0 / 0 | MTP1 | — |
| GLM-5.3 int4/int8 | 4 | 256K FP4 KV, 8 slots | 8 | 262,144 | fp4 | 1.5 | 0 / 0 | MTP1 | — |
| GLM-5.3 NF4I8 H32 g128 | 4 | 272K FP8 KV, 8 slots | 8 | 278,528 | fp8 | 1.0 | 0 / 0 | MTP1 | [JSON](../deploy/cluster_glm-5.3_nf4i8_w4.example.json) |
| GLM-5.3 Mixed346 H32 A8 g128 | 4 | 272K FP8 KV, 8 slots | 8 | 278,528 | fp8 | 1 | adaptive / idle floor 2,048 | MTP3 for 1 live, else MTP1 | [JSON](../deploy/cluster_glm-5.3_mixed346_w4.example.json) |
| DeepSeek-V4.1-Flash MXFP4/FP8 | 4 | 128K compressed KV, 6 slots | 6 | 131,072 | FP4 blocks / FP8 window | 14 | 0 / 0 | DSpark adaptive ≤4 | — |
| DeepSeek-V4.1-Flash MXFP4/FP8 | 4 | 1M compressed KV, 6 slots | 6 | 1,048,576 | FP4 blocks / FP8 window | 14 | 0 / 0 | DSpark adaptive ≤4 | — |
| DeepSeek-V4.1-Flash-1017 MXFP4/FP8 | 4 | 1M compressed KV, 8 slots | 8 | 1,048,576 | FP4 blocks / FP8 window | 1 | adaptive / idle 33,792 | DSpark 0–7 per request | [JSON](../deploy/cluster_deepseek-v4.1-flash-1017_mxfp4-fp8_w4.example.json) |
| DeepSeek-V4.1-Flash-1214 MXFP4/FP8 | 4 | 1M compressed KV, 8 slots | 8 | 1,048,576 | FP4 blocks / FP8 window | 1 | adaptive / idle 33,792 | DSpark 0–7 per request | [JSON](../deploy/cluster_deepseek-v4.1-flash-1214_mxfp4-fp8_w4.example.json) |
| DeepSeek-V4.1-Flash-1214 EXL3 2.8 bpw | 2 | 1M compressed KV, 4 slots | 4 | 1,048,576 | FP4 blocks / FP8 window | 1 | adaptive / idle 8,192 | DSpark 0–7 per request | [JSON](../deploy/cluster_deepseek-v4.1-flash-1214_exl3-2.8bpw_w2.example.json) |
| DeepSeek-V4.1-Flash-1214 EXL3 2.8 bpw | 4 | 1M compressed KV, 16 slots | 16 | 1,048,576 | FP4 blocks / FP8 window | 14 | adaptive / idle 4,096 | DSpark 0–5 per request | [JSON](../deploy/cluster_deepseek-v4.1-flash-1214_exl3-2.8bpw_w4.example.json) |
| DeepSeek-V4.1-Flash-1017 EXL3 3.5bpw | 4 | 1M compressed KV, 16 slots | 16 | 1,048,576 | FP4 blocks / FP8 window | 14 | adaptive / idle 4,096 | DSpark 0–5 per request | [JSON](../deploy/cluster_deepseek-v4.1-flash-1017_exl3-3.5bpw_w4.example.json) |
| DeepSeek-V4-Flash MXFP4/FP8 | 2 | 1M BF16 KV, 4 slots | 4 | 1,048,576 | BF16 (quantized values) | 8 | 256 / 4,096 | DSpark adaptive ≤5 | — |
| DeepSeek-V4-Flash MXFP4/FP8 | 4 | 1M BF16 KV, 6 slots | 6 | 1,048,576 | BF16 (quantized values) | 14 | 256 / 4,096 | DSpark adaptive ≤5 | — |
| MiMo-V2.6-Flash MXFP4/FP8 | 2 | 128K BF16 KV, 4 slots | 4 | 131,072 | bf16 | 1.5 | 0 / 0 | MTP1 | — |
| MiMo-V2.6-Flash MXFP4/FP8 | 2 | 256K FP8 KV, 4 slots | 4 | 262,144 | fp8 | 1.5 | 0 / 0 | MTP1 | — |
| MiMo-V2.6-Flash MXFP4/FP8 | 4 | 128K BF16 KV, 4 slots | 4 | 131,072 | bf16 | 1.5 | 0 / 0 | MTP1 | — |
| MiMo-V2.6-Flash MXFP4/FP8 | 4 | 1M BF16 KV, 4 slots | 4 | 1,048,576 | bf16 | 1.5 | 0 / 0 | MTP1 | — |
| Qwen3.8-27B FP8 | 1 | DFlash2 drafter, FP8 head, native activations, 768K FP8 KV, fp8 prefill attention, 8 slots | 8 | 786,432 | fp8 | 20 | adaptive (default) | DFlash2 adaptive ≤7 | [JSON](../deploy/cluster_qwen3.8-27b_fp8_w1.example.json) |
| Qwen3.8-27B NVFP4 | 1 | DFlash2 drafter, FP8 head, 1M FP8 KV, fp8 prefill attention, 8 slots | 8 | 1,048,576 | fp8 | 16 | adaptive (default) | DFlash2 adaptive ≤7 | [JSON](../deploy/cluster_qwen3.8-27b_nvfp4_w1.example.json) |
| Qwen3.8-27B FP8 | 2 | DFlash2 drafter, FP8 head, native activations, 2M FP8 KV, fp8 prefill attention, 8 slots | 8 | 2,097,152 | fp8 | 24 | adaptive (default) | DFlash2 adaptive ≤7 | [JSON](../deploy/cluster_qwen3.8-27b_fp8_w2.example.json) |
| Qwen3.8-27B NVFP4 | 2 | DFlash2 drafter, FP8 head, 2M FP8 KV, fp8 prefill attention, 8 slots | 8 | 2,097,152 | fp8 | 32 | adaptive (default) | DFlash2 adaptive ≤7 | [JSON](../deploy/cluster_qwen3.8-27b_nvfp4_w2.example.json) |
| Qwen3.8-27B FP8 | 4 | DFlash2 drafter, FP8 head, native activations, 2M FP8 KV, fp8 prefill attention, 8 slots | 8 | 2,097,152 | fp8 | 48 | adaptive (default) | DFlash2 adaptive ≤7 | [JSON](../deploy/cluster_qwen3.8-27b_fp8_w4.example.json) |
| Qwen3.8-27B NVFP4 | 4 | DFlash2 drafter, FP8 head, 2M FP8 KV, fp8 prefill attention, 8 slots | 8 | 2,097,152 | fp8 | 32 | adaptive (default) | DFlash2 adaptive ≤7 | [JSON](../deploy/cluster_qwen3.8-27b_nvfp4_w4.example.json) |
| Qwen3.8-27B NVFP4 | 1 | DFlash2, YaRN 512K, 1,104K FP8 KV, 2 slots | 2 | 1,130,496 | fp8 | 16 | adaptive (default) | DFlash2 adaptive ≤7 | [JSON](../deploy/cluster_qwen3.8-27b_nvfp4_w1_yarn512k.example.json) |
| Qwen3.8-27B NVFP4 | 1 | DFlash2, YaRN 768K, 1M FP8 KV, 2 slots | 2 | 1,048,576 | fp8 | 20 | adaptive (default) | DFlash2 adaptive ≤7 | [JSON](../deploy/cluster_qwen3.8-27b_nvfp4_w1_yarn768k.example.json) |
| Flint FP8/NVFP4 | 1 | 512K BF16 KV, 8 slots | 8 | 524,288 | bf16 | 3 | adaptive (default) | plain | [JSON](../deploy/cluster_flint_fp8-nvfp4_w1.example.json) |
| Flint FP8/NVFP4 | 2 | 512K BF16 KV, 8 slots | 8 | 524,288 | bf16 | 3 | adaptive (default) | plain | [JSON](../deploy/cluster_flint_fp8-nvfp4_w2.example.json) |
| Flint FP8/NVFP4 | 4 | 512K BF16 KV, 8 slots | 8 | 524,288 | bf16 | 3 | adaptive (default) | plain | [JSON](../deploy/cluster_flint_fp8-nvfp4_w4.example.json) |
| Inkling 2 Mini NVFP4/MXFP8 | 1 | native activations, DFlash2 adaptive 0–7, 384K BF16 KV, 8 slots | 8 | 393,216 | bf16 | 3 | adaptive (default) | DFlash2 adaptive 0–7 | [JSON](../deploy/cluster_inkling-2-mini_nvfp4-mxfp8_w1.example.json) |
| Inkling 2 Mini NVFP4/MXFP8 | 2 | native activations, DFlash2 adaptive 0–7, 768K BF16 KV, 8 slots | 8 | 786,432 | bf16 | 3 | adaptive (default) | DFlash2 adaptive 0–7 | [JSON](../deploy/cluster_inkling-2-mini_nvfp4-mxfp8_w2.example.json) |
| Inkling 2 Mini NVFP4/MXFP8 | 4 | native activations, DFlash2 adaptive 0–7, 1.5M BF16 KV, 8 slots | 8 | 1,572,864 | bf16 | 3 | adaptive (default) | DFlash2 adaptive 0–7 | [JSON](../deploy/cluster_inkling-2-mini_nvfp4-mxfp8_w4.example.json) |
| Inkling 2 Mini NVFP4/MXFP8 | 4 | loop guidance 0.3, native activations, DSpark adaptive 0–7, 1.3M BF16 KV, 8 slots | 8 | 1,376,256 | bf16 | 3 | adaptive (default) | DSpark adaptive 0–7 | [JSON](../deploy/cluster_inkling-2-mini_nvfp4-mxfp8_w4_guided.example.json) |
| Ergo EXL3 3.08 bpw v2 | 4 | DSpark adaptive 0–7, 590K FP8 KV, 4 slots | 4 | 589,824 | fp8 | 0.5625 | adaptive / idle floor 2,048 | DSpark adaptive 0–7 | [JSON](../deploy/cluster_ergo_exl3-3.08bpw-v2_w4.example.json) |
| Ergo EXL3 3.08 bpw | 4 | DSpark adaptive 0–7, 481K FP8 KV, 4 slots | 4 | 481,280 | fp8 | 1 | adaptive (default) | DSpark adaptive 0–7 | [JSON](../deploy/cluster_ergo_exl3-3.08bpw_w4.example.json) |
| Qwen4-35B-A3B FP8 | 1 | FP8 dense and head, mapped n-gram table, 1M FP8 KV, 8 slots, MTP2 | 8 | 1,048,576 | fp8 | 6 | adaptive / idle 4,096 | MTP2 | [JSON](../deploy/cluster_qwen4-35b-a3b_fp8_w1.example.json) |
| Qwen4-35B-A3B FP8 | 2 | BF16 dense, resident n-gram table, 1M BF16 KV, 8 slots, MTP3 | 8 | 1,048,576 | bf16 | 6 | adaptive / idle floor 4,096 | MTP3 | [JSON](../deploy/cluster_qwen4-35b-a3b_fp8_w2.example.json) |

<!-- END config -->

| Option | Meaning |
|---|---|
| GLM Flash NVFP4/FP8 | [Mixed checkpoint](model_cards/GLM-5.3-Flash-NVFP4-FP8.md): NVFP4 routed experts; remaining tensors retain their FP8-release formats |
| GLM KV formats | BF16, FP8 and FP4 are selectable latent-cache formats. FP8/FP4 reduce storage and change attention values; model weights are unchanged. The added 256K FP4 configuration has performance measurements only, with no quality evaluation in this refresh |
| Qwen NVFP4, FP8/BF16 dense | Format of dense projections; expert weights stay NVFP4. The BF16 variant uses `dense_weights=checkpoint`, `fp8_head=gemv` |
| Qwen NVFP4, YaRN 512K | Extended-context RoPE configuration; n-gram tables remain mapped from NVMe, as in the other NVFP4 rows |
| Qwen RadixArk NVFP4 | Separate RadixArk checkpoint; one-node template uses MTP2 and 4K prefill chunks, two-node template uses MTP4 and a 512K shared KV pool. The benchmark follows the JSON templates |
| Qwen AutoRound | Single-node int4/int8 hybrid, FP8 dense projections, MTP3; optional draft-vocabulary slicing is off |
| Qwen AutoRound, prefill optimizations on | `prefill_bf16_partials` and `prefill_fp8_gemm` enabled, as in the template. These change prefill arithmetic; the separate row measures their effect |
| Qwen NVFP4 (QAD) | [Quantization-aware distilled export](model_cards/Qwen3.8-Flash-Next-NVFP4-QAD.md) served as shipped: MXFP8 dense projections and shared experts, the NVFP4 n-gram table resident on the node, F32 norms; `dense_weights=fp8`, `fp8_head=mma` for the BF16 remainder. Measured with the adaptive prefill defaults |
| MiMo, two-node BF16 KV | Two-node template with `kv_dtype=bf16`, `kv_capacity=131072`; the FP8 row uses a 256K pool |
| DeepSeek-V4.1 | FP4 block format for the main KV cache and FP8 block format for the sliding window. No selectable KV format |
| DeepSeek-V4.1, prefill | `prefill=bounded`: decoder work is limited to the final window of each prompt |
| DeepSeek-V4 | 0731 checkpoint with DSpark; BF16 cache rows hold the release's FP8-quantized values. No selectable KV format |
| Qwen 27B | The NVFP4 deployments use DFlash2. The FP8 rows retain their earlier native MTP and DFlash2 comparisons. |

## Workload and timing

| Setting | Serving / decode modes | Long context |
|---|---|---|
| Prompts | Repository prose, code, JSON, math and chat corpus | Deterministic parcel documents |
| Cold-prefill input | Prepared GSM8K text; two or three distinct prefixes per target, as specified in Serving performance | First request for each parcel document |
| Output budget | 256 tokens per request | 256 tokens per request |
| Repetitions | Three per class and concurrency | One cold request, then two identical requests |
| Sampling | Greedy, temperature zero | Greedy, temperature zero |
| Thinking | The serving sweep requests visible answers. GLM-5.4, NemoChonk and Muse Glimmer use text completion. Earlier GLM-5.3 and Inkling 2 rows include default reasoning. | Server default |
| Cold-prefill thinking | Disabled where supported. GLM, MiniMax, Inkling 2, Muse Glimmer and NemoChonk probes use the recorded server default | Server default |
| Prefix cache | Enabled; repetitions reuse prompts | Enabled; first request must report zero cached tokens |
| Concurrency | C1/C2/C4/C8, plus C16 on 16-slot templates; mode comparisons use C1 | C1 |
| Summary | Range across five class medians | Median across three requests; cold prefill is the first request |

The class sweep requests `enable_thinking=false` on the chat endpoint.
If the server rejects that switch, the client sends the same task to
`/v1/completions`. Python uses the task as a module docstring followed
by `from __future__ import annotations`. Other classes use instruction
and response headings. For JSON the prompt ends with a Markdown JSON
fence. The model generates the opening bracket and all array data.
Prose, math and chat request at least 500 words to keep generation on
one task until the 256-token cap. Only prefill processes the headers.
Each request records its endpoint and the hash of the actual prompt.

GLM-5.4 uses a worked-example heading for math and a technical article
prompt for chat. Both request at least 500 words. The model generates the
entire solution or article. The isolation check uses the original chat
endpoint with thinking enabled.

NemoChonk Nano uses literal `[INST]` and `[/INST]` delimiters around
the prose and math tasks and the 500-word instruction. An empty
`[THINK][/THINK]` block precedes the visible answer. For chat, the
client asks for a 500-word technical article on the same question
and ends with a “Detailed explanation” heading. Generic headings
sometimes led to a second turn. The Python docstring asks for a
definition immediately after the imports because the arithmetic
parser otherwise spent its budget on operator tables. JSON keeps
the shared prompt. No answer text or Python definition is prefilled.

For Avifenesh 1214, the code class uses the same Python completion
format on both two and four nodes. In chat mode the four-node reply
to the SSE parser task reached the cap just after `@dataclass` and
`class`, before the class name. The completion format preserves the
task, 256-token limit and check for a visible definition. The other
four classes still use chat with thinking off. HumanEval uses its
own unchanged chat prompts.

Hy4.1-flash uses chat with thinking disabled for all five serving classes.
For code, the client appends “Output only Python code. Start with a
function or class definition immediately after any imports.” The original
LRU and safetensors chat responses spent the 256 tokens on introductions,
documentation and imports. Text completion repeated the import. The
revised prompt supplies no code. All 45 code responses contained a visible
definition. HumanEval keeps its own prompts.

Ling 3.3 Flash uses the same code instruction as Hy4.1-flash. In the
first C2 attempt the safetensors response spent its 256 tokens on an
introduction and a module docstring. The new run used chat with thinking
disabled for all five classes. All 45 code replies contained a definition.
The code instruction applies to serving and transcript checks only.
HumanEval uses its original tasks.

Both Qwen4-35B-A3B templates use that Python completion format for the
code class too. On one and two nodes, the safetensors header reader
chat response spent all 256 tokens on documentation and examples. All
15 code tasks produced a visible definition in completion mode on each
template. The other four classes, HumanEval and cold prefill probes
keep their original prompts. Compare code rates only across runs that
use the same prompt format.

Muse Glimmer uses its own user and `assistant to=user` headers for
prose, math and chat. With generic Markdown headings the model sometimes
repeated the task in a new turn. The user message carries the same task
and length instruction. No answer text is prefilled. Python and JSON
retain the shared completion prompts.

The client and row reader reject missing visible output, hidden reasoning
and extra turn headers in completions. Python must contain a function or
class definition. JSON must start an array with at least one complete
nonempty object. The last object can be cut short by the token budget.
These checks establish what was generated. They do not score correctness.
Explicit `--think` runs are diagnostic.

- Muse Glimmer puts the cold probe's reference sentence in the system turn, with the sample or context bucket identifier ahead of the deployment tag. This avoids sharing a 64-token KV block inside the template's system message. Every cold probe must report zero cached tokens and the full prompt length computed.
- Each concurrency phase uses distinct prompts. Different concurrency levels use different subsets of the same class corpus.
- Engine rate is `1000 × (tokens_generated − prompts_prefilled) / step_ms`.
- Decode latency is `step_ms / decode_steps`. Speculative decoding can commit several tokens per pass, so latency and token throughput describe different quantities.
- Wall rate is total completion tokens divided by the interval from launching a request group until its last completion. SSE update counts are not token counts.
- Scheduler counters must reconcile with all completed requests before the next phase starts. Ranges describe prompt variation, not confidence intervals.

### What a deployment's row set contains

One template, measured as shipped on the bench port, yields every row the tables above and below keep for it. `scripts/serve_campaign.py run --config <template> --out <dir>` runs the set in one command and `rows` prints the cells in table order:

| Table | Measurement | Client |
|---|---|---|
| Decode throughput by concurrency; request wall throughput; single-request decode by class | C1/C2/C4/C8, plus C16 on 16-slot templates, over the five prompt classes, three repetitions, 256 tokens; the engine's decode-only rate and the wall rate per phase | `timed_load.py` |
| Cold prefill | 512 / 2K / 8K / 32K, three distinct uncached prefixes each, thinking off where supported; otherwise the recorded template default | `serve_prefill_probe.py` |
| Long context (decode at context, prefill per bucket) | 0 / 32K / 64K / 128K / 256K / 512K parcel documents: one cold request, two identical | `serve_context_matrix.py` |
| Quality | 164 HumanEval, 300 GSM8K and 100 extraction items (564 total) at the deployment's slot count; a response cut at the standard cap is asked once more at the 8,192 retry cap (counted in its own column, never scored) | `serve_eval.py` |
| Transcript checks | the API check; five classes × three greedy transcripts in the shipped mode and again in a second boot without the drafter (the plain/default match); prompt 0 alone against beside slots−1 others (the isolation check) | `serve_api_check.py`, `serve_load.py` |
| Decode modes | a boot per extra mode (`--mode NAME="<knobs>"`): the C1 sweep; DeepSeek DSpark columns boot with `--mtp-depth N --no-mtp-schedule` (a fixed verify depth; a scheduled template refuses a fixed depth without the second flag) and the plain column with `--no-mtp` | `timed_load.py` |

MiniMax ships native DSpark with eight slots, adaptive verification at
1/3/5/7, and a learned block of seven proposals (`--mtp-depth 7`). To measure a
fixed smaller verification depth N, use `--mtp-schedule
--mtp-schedule-min-depth N --mtp-schedule-options 2
--mtp-schedule-lambda 1000000 --mtp-schedule-fixed-lambda`; the large fixed
penalty selects the smaller option. `--no-mtp-schedule` verifies all seven,
and `--no-mtp` is plain decode. Do not change the learned block length to
produce these controls. Fresh slots and slots requiring a new eager draft
still take the scheduler's mandatory full-block verification; the smaller
depth applies once their confidence is available.

### Validity

A row set is valid when, recorded beside the cells: the source revision and the binary's hash (one binary for a comparison set; a change that cannot touch a row's path may be noted instead of re-measured); the resolved deployment; every rank's swap at zero and its binary the one under test, before and after the measurements (the ranks run in the launcher's swap-limited scopes, `DGPP_NO_SWAP=1`); zero cached tokens in every cold probe; the ranks' operation streams identical at teardown. The fabric is otherwise idle: no build, no bench and no other world on any node while a row set runs, and production is down for the window and restored once after it. The template's memory plan must leave room at listening (a one-node boot ends 6–8 GiB below its plan, two nodes 4–5, four nodes 2): a rank that swaps invalidates the set.

### Reporting

Decode and prefill are independent attributes and are reported separately: decode tok/s by concurrency as the throughput figure, cold prefill in seconds, and the wall rate only as the labelled service-level table. Cells are medians (three repetitions; three requests per context bucket) and ranges span the five class medians. Every table names its source revision in the measurement-set table; a re-measured row replaces the old one rather than sitting beside it, and raw records stay out of Git.

## Single-request decode by class

Each cell is the median engine decode rate in tokens/s for three greedy
runs. [NemoChonk](model_cards/NemoChonk-Flash-422B-A24B-Preview.md#decode)
and [Muse Glimmer](model_cards/Muse-Glimmer-1.5-30B-NVFP4.md#measured-performance)
measure visible answers for every class. Older rows can include reasoning.

<!-- BEGIN classes -->

| Model / weights | Nodes | Options | Prose | Code | JSON | Math | Chat |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Muse Glimmer 1.5 30B NVFP4 | 1 | native activations, DFlash2 fixed 7, 512K BF16 KV, 8 slots | 21.4 | 60.6 | 62.0 | 38.9 | 23.1 |
| Muse Glimmer 1.5 30B NVFP4 | 2 | native activations, DFlash2 fixed 7, 512K BF16 KV, 8 slots | 40.5 | 94.5 | 109.7 | 81.6 | 40.5 |
| Muse Glimmer 1.5 30B NVFP4 | 4 | native activations, DFlash2 adaptive 1–7, 512K BF16 KV, 8 slots | 71.9 | 147.9 | 185.9 | 148.0 | 72.1 |
| NemoChonk Flash Preview MXFP4/BF16 | 4 | standard, 1M FP8 KV, 8 slots, adaptive MTP ≤7 | 55.7 | 58.0 | 87.3 | 57.7 | 41.2 |
| NemoChonk Flash Preview MXFP4/BF16 | 4 | fast (lossy WY + MXFP8), 1M FP8 KV, 8 slots, adaptive MTP ≤7 | 56.0 | 58.0 | 87.4 | 57.7 | 41.2 |
| GLM-5.4 Xylolabs EXL3 3.0 bpw | 4 | 80K FP8 KV, 8 slots, adaptive DFlash2 ≤7 | 30.6 | 40.5 | 52.1 | 43.4 | 25.0 |
| GLM-5.4 HawkBearPig EXL3 4.00 bpw v2 | 4 | 80K FP8 KV, 8 slots, adaptive DFlash2 ≤7 | 27.0 | 33.5 | 42.9 | 36.4 | 24.8 |
| GLM-5.4 HawkBearPig EXL3 4.00 bpw v2 | 4 | 80K FP8 KV, 8 slots, plain | 16.7 | 16.7 | 16.7 | 16.7 | 16.7 |
| Ling 3.3 Flash NVFP4 | 4 | 1M BF16 KV, 8 slots, DSpark adaptive 0/3/5 | 41.2 | 62.3 | 88.2 | 65.4 | 37.7 |
| Hy4.1-flash BF12 | 4 | 256K BF16 KV, 8 slots, adaptive DFly2.1 ≤3 | 53.2 | 71.3 | 82.0 | 84.6 | 53.4 |
| NemoChonk Nano Preview MXFP4/MXFP8 | 1 | native activations, 1M FP8 KV, 8 slots, MTP 3 | 41.2 | 56.0 | 69.7 | 60.1 | 39.9 |
| NemoChonk Nano Preview MXFP4/MXFP8 | 2 | native activations, 1M FP8 KV, 8 slots, MTP 3 | 66.2 | 92.2 | 114.1 | 87.7 | 65.4 |
| NemoChonk Nano Preview MXFP4/MXFP8 | 4 | native activations, 1M FP8 KV, 8 slots, MTP 3 | 114.2 | 163.7 | 189.4 | 150.1 | 113.9 |
| MiniMax-M3.1-Flash NVFP4/MXFP8 | 4 | native activations, DSpark adaptive 1/3/5/7, 2M NVFP4 KV, 8 slots | 34.3 | 38.6 | 43.0 | 51.4 | 30.0 |
| GLM-5.3-Flash NVFP4/FP8 | 2 | 160K FP8 KV, 4 slots | 38.6 | 45.5 | 44.3 | 42.9 | 35.6 |
| GLM-5.3-Flash NVFP4/FP8 | 2 | 256K FP8 KV, 2 slots | 34.2 | 36.0 | 36.1 | 34.8 | 30.7 |
| GLM-5.3-Flash NVFP4/FP8 | 4 | 768K BF16 KV, 4 slots | 71.5 | 78.0 | 76.0 | 72.8 | 66.9 |
| GLM-5.3-Flash FP8 | 4 | 384K BF16 KV, 4 slots | 49.6 | 50.6 | 51.5 | 50.1 | 46.7 |
| GLM-5.3-Flash FP8 | 4 | 512K BF16 KV, 4 slots, 2 GiB prefix cache | 49.5 | 50.7 | 51.6 | 50.2 | 46.8 |
| Qwen3.8-Flash-Next NVFP4 | 1 | FP8 dense | 43.5 | 51.1 | 51.9 | 49.1 | 45.9 |
| Qwen3.8-Flash-Next NVFP4 | 1 | BF16 dense | 33.9 | 37.3 | 38.0 | 36.1 | 31.2 |
| Qwen3.8-Flash-Next NVFP4 | 2 | FP8 dense | 67.5 | 73.6 | 74.9 | 72.3 | 62.3 |
| Qwen3.8-Flash-Next NVFP4 | 2 | FP8 dense, YaRN 512K, 2 slots | 65.0 | 74.4 | 75.9 | 72.3 | 65.0 |
| Qwen3.8-Flash-Next NVFP4 (RadixArk) | 1 | FP8 dense, 256K BF16 KV, 4 slots, MTP2 | 47.5 | 59.5 | 61.0 | 54.7 | 44.2 |
| Qwen3.8-Flash-Next NVFP4 (RadixArk) | 2 | FP8 dense, 512K BF16 KV, 4 slots, MTP4 | 52.1 | 90.2 | 96.9 | 79.7 | 53.1 |
| Qwen3.8-Flash-Next NVFP4 (Swift 1.5) | 2 | FP8 dense, 1M BF16 KV, 4 slots, MTP4 | 61.4 | 96.9 | 106.1 | 87.8 | 54.2 |
| Qwen3.8-Flash-Next FP8 | 2 | 256K BF16 KV, 4 slots, MTP3 | 53.6 | 78.0 | 86.5 | 73.5 | 51.9 |
| Qwen3.8-Flash-Next FP8 | 4 | 1,028K BF16 KV, 4 slots, MTP3 | 86.6 | 116.5 | 132.5 | 112.7 | 83.2 |
| Qwen3.8-Flash-Next AutoRound int4/int8 | 1 | 256K BF16 KV, 4 slots, MTP3 | 43.4 | 59.7 | 69.8 | 60.9 | 45.6 |
| Qwen3.8-Flash-Next AutoRound int4/int8 | 1 | 256K BF16 KV, 4 slots, MTP3, prefill optimizations on | 44.2 | 59.4 | 71.6 | 63.9 | 46.8 |
| Qwen3.8-Flash-Next NVFP4 (QAD) | 1 | MXFP8 dense, resident n-gram table, 128K BF16 KV, 4 slots | 43.6 | 48.2 | 50.2 | 47.6 | 41.1 |
| Qwen3.8-Flash-Next FP4-Local | 1 | MXFP8 dense, mapped n-gram table, 1M FP8 KV, 4 slots, MTP3 + lookup | 39.3 | 73.6 | 82.2 | 72.5 | 38.3 |
| GLM-5.3 int4/int8 | 4 | 120K BF16 KV, 8 slots | 30.1 | 31.4 | 31.3 | 30.0 | 28.3 |
| GLM-5.3 int4/int8 | 4 | 208K FP8 KV, 8 slots | 30.1 | 30.4 | 30.4 | 29.8 | 27.0 |
| GLM-5.3 int4/int8 | 4 | 256K FP4 KV, 8 slots | 29.9 | 29.2 | 30.5 | 29.6 | 27.4 |
| GLM-5.3 Mixed346 H32 A8 g128 | 4 | 272K FP8 KV, 8 slots | 38.2 | 38.9 | 41.1 | 34.9 | 29.2 |
| DeepSeek-V4.1-Flash MXFP4/FP8 | 4 | 128K compressed KV, 6 slots | 42.1 | 64.9 | 77.9 | 62.8 | 46.4 |
| DeepSeek-V4.1-Flash MXFP4/FP8 | 4 | 1M compressed KV, 6 slots | 41.8 | 65.0 | 78.2 | 62.9 | 46.2 |
| DeepSeek-V4.1-Flash-1017 MXFP4/FP8 | 4 | 1M compressed KV, 8 slots | 72.2 | 111.2 | 147.3 | 120.4 | 76.6 |
| DeepSeek-V4.1-Flash-1214 MXFP4/FP8 | 4 | 1M compressed KV, 8 slots | 73.7 | 116.4 | 143.9 | 124.7 | 76.5 |
| DeepSeek-V4.1-Flash-1214 EXL3 2.8 bpw | 2 | 1M compressed KV, 4 slots | 54.1 | 90.7 | 98.6 | 85.5 | 57.7 |
| DeepSeek-V4.1-Flash-1214 EXL3 2.8 bpw | 4 | 1M compressed KV, 16 slots | 84.2 | 136.2 | 163.3 | 144.7 | 84.1 |
| DeepSeek-V4.1-Flash-1017 EXL3 3.5bpw | 4 | 1M compressed KV, 16 slots | 67.5 | 96.2 | 142.6 | 127.6 | 76.0 |
| DeepSeek-V4-Flash MXFP4/FP8 | 2 | 1M BF16 KV, 4 slots | 40.8 | 62.1 | 73.6 | 58.8 | 43.8 |
| DeepSeek-V4-Flash MXFP4/FP8 | 4 | 1M BF16 KV, 6 slots | 65.7 | 114.5 | 128.2 | 94.8 | 70.8 |
| MiMo-V2.6-Flash MXFP4/FP8 | 2 | 128K BF16 KV, 4 slots | 43.5 | 46.2 | 49.0 | 46.3 | 43.4 |
| MiMo-V2.6-Flash MXFP4/FP8 | 2 | 256K FP8 KV, 4 slots | 42.7 | 45.1 | 47.0 | 45.8 | 40.5 |
| MiMo-V2.6-Flash MXFP4/FP8 | 4 | 128K BF16 KV, 4 slots | 75.5 | 81.2 | 85.1 | 84.2 | 74.4 |
| MiMo-V2.6-Flash MXFP4/FP8 | 4 | 1M BF16 KV, 4 slots | 75.6 | 81.5 | 85.7 | 84.5 | 74.8 |
| Qwen3.8-27B FP8 | 1 | DFlash2 drafter, FP8 head, native activations, 768K FP8 KV, fp8 prefill attention, 8 slots | 21.6 | 35.4 | 48.1 | 38.4 | 20.7 |
| Qwen3.8-27B NVFP4 | 1 | DFlash2 drafter, FP8 head, 1M FP8 KV, fp8 prefill attention, 8 slots | 24.9 | 44.2 | 59.9 | 49.8 | 26.4 |
| Qwen3.8-27B FP8 | 2 | DFlash2 drafter, FP8 head, native activations, 2M FP8 KV, fp8 prefill attention, 8 slots | 38.7 | 64.0 | 86.6 | 67.8 | 37.0 |
| Qwen3.8-27B NVFP4 | 2 | DFlash2 drafter, FP8 head, 2M FP8 KV, fp8 prefill attention, 8 slots | 43.7 | 82.4 | 103.1 | 85.7 | 45.8 |
| Qwen3.8-27B FP8 | 4 | DFlash2 drafter, FP8 head, native activations, 2M FP8 KV, fp8 prefill attention, 8 slots | 59.4 | 101.1 | 136.8 | 107.2 | 57.7 |
| Qwen3.8-27B NVFP4 | 4 | DFlash2 drafter, FP8 head, 2M FP8 KV, fp8 prefill attention, 8 slots | 68.3 | 115.3 | 175.2 | 142.2 | 73.0 |
| Qwen3.8-27B NVFP4 | 1 | DFlash2, YaRN 512K, 1,104K FP8 KV, 2 slots | 26.5 | 44.8 | 61.0 | 45.7 | 27.1 |
| Qwen3.8-27B NVFP4 | 1 | DFlash2, YaRN 768K, 1M FP8 KV, 2 slots | 26.4 | 38.4 | 60.9 | 46.7 | 27.1 |
| Flint FP8/NVFP4 | 1 | 512K BF16 KV, 8 slots | 58.0 | 57.5 | 57.2 | 56.2 | 56.6 |
| Flint FP8/NVFP4 | 2 | 512K BF16 KV, 8 slots | 104.3 | 105.2 | 105.1 | 104.8 | 104.5 |
| Flint FP8/NVFP4 | 4 | 512K BF16 KV, 8 slots | 155.3 | 156.9 | 154.8 | 158.9 | 158.8 |
| Inkling 2 Mini NVFP4/MXFP8 | 1 | native activations, DFlash2 adaptive 0–7, 384K BF16 KV, 8 slots | 63.8 | 90.3 | 67.1 | 92.0 | 57.3 |
| Inkling 2 Mini NVFP4/MXFP8 | 2 | native activations, DFlash2 adaptive 0–7, 768K BF16 KV, 8 slots | 98.1 | 152.0 | 112.6 | 155.1 | 110.8 |
| Inkling 2 Mini NVFP4/MXFP8 | 4 | native activations, DFlash2 adaptive 0–7, 1.5M BF16 KV, 8 slots | 164.2 | 231.9 | 166.0 | 257.8 | 139.8 |
| Inkling 2 Mini NVFP4/MXFP8 | 4 | loop guidance 0.3, native activations, DSpark adaptive 0–7, 1.3M BF16 KV, 8 slots | 100.0 | 172.7 | 120.2 | 159.6 | 101.9 |
| Ergo EXL3 3.08 bpw v2 | 4 | DSpark adaptive 0–7, 590K FP8 KV, 4 slots | 38.5 | 48.6 | 62.1 | 52.2 | 31.7 |
| Ergo EXL3 3.08 bpw | 4 | DSpark adaptive 0–7, 481K FP8 KV, 4 slots | 40.1 | 45.2 | 52.9 | 49.6 | 32.3 |
| Qwen4-35B-A3B FP8 | 1 | FP8 dense and head, mapped n-gram table, 1M FP8 KV, 8 slots, MTP2 | 77.7 | 94.1 | 109.9 | 95.1 | 76.4 |
| Qwen4-35B-A3B FP8 | 2 | BF16 dense, resident n-gram table, 1M BF16 KV, 8 slots, MTP3 | 95.2 | 149.6 | 170.6 | 147.8 | 100.6 |

<!-- END classes -->

## Decode modes

Each range covers five C1 class medians in engine decode tokens/s.
MTP1 through MTP4 use fixed chains of one through four draft tokens.
Numbered DSpark columns give the fixed verification depth. The schedule
in the configuration table governs the shipped C1 result.

The native MTP table compares fixed depths. GLM-5.3 Mixed346 verifies
three drafts with one live request and one draft with more. GLM-5.3 Flash
verifies two drafts with one or two live requests and one draft above that. The Flash-Next FP4-Local controls turn
off lookup drafting, including the MTP3 control. Its serving result
includes lookup. A dash or **Not swept** means no separate timing
was taken for that option.

<!-- BEGIN modes -->

### Native MTP

| Model / weights | Nodes | Options | Default | Plain | MTP1 | MTP2 | MTP3 | MTP4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GLM-5.3-Flash NVFP4/FP8 | 2 | 160K FP8 KV, 4 slots | MTP2 for 1–2 live, else MTP1 | 25.6–25.6 | 34.1–40.0 | 35.6–45.6 | 31.6–43.2 | Not swept |
| GLM-5.3-Flash NVFP4/FP8 | 2 | 256K FP8 KV, 2 slots | MTP1 | 23.9–24.0 | 30.7–36.1 | 31.6–40.6 | 27.4–37.8 | Not swept |
| GLM-5.3-Flash NVFP4/FP8 | 4 | 768K BF16 KV, 4 slots | MTP2 for 1–2 live, else MTP1 | 43.0–43.2 | 63.3–69.5 | 66.9–78.2 | 61.9–76.3 | Not swept |
| GLM-5.3-Flash FP8 | 4 | 384K BF16 KV, 4 slots | MTP1 | 34.6–34.7 | 46.7–51.5 | 44.9–55.0 | 39.9–50.0 | Not swept |
| GLM-5.3-Flash FP8 | 4 | 512K BF16 KV, 4 slots, 2 GiB prefix cache | MTP1 | 34.3–34.4 | 46.8–51.6 | 44.9–55.0 | 39.9–50.1 | Not swept |
| Qwen3.8-Flash-Next NVFP4 | 1 | FP8 dense | MTP1 | 31.8–31.9 | 43.5–51.9 | 45.5–66.1 | 44.2–73.8 | Not swept |
| Qwen3.8-Flash-Next NVFP4 | 1 | BF16 dense | MTP1 | 24.2 | 31.2–38.0 | 36.1–47.7 | 33.0–54.6 | Not swept |
| Qwen3.8-Flash-Next NVFP4 | 2 | FP8 dense | MTP1 | 46.5–48.0 | 62.3–74.9 | 65.5–91.1 | 61.2–100.5 | Not swept |
| Qwen3.8-Flash-Next NVFP4 | 2 | FP8 dense, YaRN 512K, 2 slots | MTP1 | 47.9–48.0 | 65.0–75.9 | 66.2–91.4 | 61.2–100.5 | Not swept |
| Qwen3.8-Flash-Next NVFP4 (RadixArk) | 1 | FP8 dense, 256K BF16 KV, 4 slots, MTP2 | MTP2 | 32.0–32.1 | 42.4–50.2 | 44.2–61.0 | 40.5–67.7 | Not swept |
| Qwen3.8-Flash-Next NVFP4 (RadixArk) | 2 | FP8 dense, 512K BF16 KV, 4 slots, MTP4 | MTP4 | 46.8–47.5 | 64.1–76.3 | 66.7–91.2 | 64.6–102.7 | 52.1–96.9 |
| Qwen3.8-Flash-Next FP8 | 2 | 256K BF16 KV, 4 slots, MTP3 | MTP3 | 35.4–35.6 | 48.6–58.5 | 53.0–76.2 | 51.9–86.5 | 48.8–91.0 |
| Qwen3.8-Flash-Next FP8 | 4 | 1,028K BF16 KV, 4 slots, MTP3 | MTP3 | 52.5–52.6 | 75.5–89.6 | 83.2–115.8 | 83.2–132.5 | 71.4–136.6 |
| Qwen3.8-Flash-Next AutoRound int4/int8 | 1 | 256K BF16 KV, 4 slots, MTP3 | MTP3 | 30.2–30.3 | 42.1–48.9 | 45.3–61.1 | 43.4–69.8 | 35.7–66.5 |
| Qwen3.8-Flash-Next AutoRound int4/int8 | 1 | 256K BF16 KV, 4 slots, MTP3, prefill optimizations on | MTP3 | 30.9–31.1 | 42.0–49.4 | 43.6–61.4 | 44.2–71.6 | 36.4–68.4 |
| Qwen3.8-Flash-Next NVFP4 (QAD) | 1 | MXFP8 dense, resident n-gram table, 128K BF16 KV, 4 slots | MTP1 | 30.4–30.5 | 41.1–50.2 | 44.1–63.6 | 42.3–73.7 | Not swept |
| Qwen3.8-Flash-Next FP4-Local | 1 | MXFP8 dense, mapped n-gram table, 1M FP8 KV, 4 slots, MTP3 + lookup | MTP3 + lookup | 32.0–32.1 | 44.7–53.8 | 47.1–67.3 | 47.1–78.1 | Not swept |
| GLM-5.3 int4/int8 | 4 | 120K BF16 KV, 8 slots | MTP1 | 19.7–20.0 | 28.3–31.4 | 28.9–33.6 | 26.3–33.1 | Not swept |
| GLM-5.3 int4/int8 | 4 | 208K FP8 KV, 8 slots | MTP1 | 20.0–20.1 | 27.0–30.4 | 25.8–34.9 | 23.8–33.1 | Not swept |
| GLM-5.3 int4/int8 | 4 | 256K FP4 KV, 8 slots | MTP1 | 20.0–20.1 | 27.4–30.5 | 27.0–34.3 | 23.2–34.1 | Not swept |
| GLM-5.3 Mixed346 H32 A8 g128 | 4 | 272K FP8 KV, 8 slots | MTP3 for 1 live, else MTP1 | 21.3–21.4 | 29.3–32.9 | 30.8–38.1 | 29.3–41.4 | Not swept |
| Qwen4-35B-A3B FP8 | 1 | FP8 dense and head, mapped n-gram table, 1M FP8 KV, 8 slots, MTP2 | MTP2 | 51.0–51.1 | 73.7–87.1 | 76.4–109.9 | 73.9–122.9 | Not swept |
| Qwen4-35B-A3B FP8 | 2 | BF16 dense, resident n-gram table, 1M BF16 KV, 8 slots, MTP3 | MTP3 | 65.5–65.8 | 91.8–112.3 | 96.4–146.9 | 95.2–170.6 | Not swept |

### MiMo: MTP and DFlash

| Model / weights | Nodes | Options | Default | Plain | MTP1 | MTP2 | MTP3 | DFlash |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MiMo-V2.6-Flash MXFP4/FP8 | 2 | 128K BF16 KV, 4 slots | MTP1 | 33.4–33.5 | 43.4–49.0 | 40.0–52.2 | 34.8–48.4 | Not loaded by engine |
| MiMo-V2.6-Flash MXFP4/FP8 | 2 | 256K FP8 KV, 4 slots | MTP1 | 33.6–33.7 | 40.5–47.0 | 38.2–51.6 | 32.1–47.1 | Not loaded by engine |
| MiMo-V2.6-Flash MXFP4/FP8 | 4 | 128K BF16 KV, 4 slots | MTP1 | 56.1–56.3 | 74.4–85.1 | 70.6–90.9 | 60.3–87.5 | Not loaded by engine |
| MiMo-V2.6-Flash MXFP4/FP8 | 4 | 1M BF16 KV, 4 slots | MTP1 | 56.8–57.1 | 74.8–85.7 | 71.2–92.0 | 60.4–87.6 | Not loaded by engine |

### DeepSeek DSpark

The native 1017 and 1214 templates share the same engine settings. The
fixed-depth sweep ran on 1214. Both 1017 rows report only their own
shipped schedules. EXL3 keeps 16 slots and limits the draft depth to
five to fit the 96-row batch.

| Model / weights | Nodes | Options | Default | Plain | DSpark 1 | DSpark 2 | DSpark 3 | DSpark 4 | DSpark 5 | DSpark 6 | DSpark 7 | DSpark adaptive |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DeepSeek-V4.1-Flash MXFP4/FP8 | 4 | 128K compressed KV, 6 slots | DSpark adaptive ≤4 | 31.8–32.1 | 39.4–47.5 | 43.0–61.4 | 40.3–70.1 | — | 34.2–84.9 | — | — | 42.1–77.9 |
| DeepSeek-V4.1-Flash MXFP4/FP8 | 4 | 1M compressed KV, 6 slots | DSpark adaptive ≤4 | 31.3–32.2 | 39.1–47.1 | 43.0–61.7 | 40.2–69.9 | — | 35.1–85.0 | — | — | 41.8–78.2 |
| DeepSeek-V4.1-Flash-1017 MXFP4/FP8 | 4 | 1M compressed KV, 8 slots | DSpark 0–7 per request | — | — | — | — | — | — | — | — | 72.2–147.3 |
| DeepSeek-V4.1-Flash-1214 MXFP4/FP8 | 4 | 1M compressed KV, 8 slots | DSpark 0–7 per request | 52.3–52.8 | 63.8–76.2 | 70.3–100.2 | 70.1–116.9 | 64.9–133.3 | 59.7–129.6 | 56.7–147.1 | 55.3–141.8 | 73.7–143.9 |
| DeepSeek-V4.1-Flash-1214 EXL3 2.8 bpw | 2 | 1M compressed KV, 4 slots | DSpark 0–7 per request | — | — | — | — | — | — | — | — | 54.1–98.6 |
| DeepSeek-V4.1-Flash-1214 EXL3 2.8 bpw | 4 | 1M compressed KV, 16 slots | DSpark 0–5 per request | — | — | — | — | — | — | — | — | 84.1–163.3 |
| DeepSeek-V4.1-Flash-1017 EXL3 3.5bpw | 4 | 1M compressed KV, 16 slots | DSpark 0–5 per request | — | — | — | — | — | — | — | — | 67.5–142.6 |
| DeepSeek-V4-Flash MXFP4/FP8 | 2 | 1M BF16 KV, 4 slots | DSpark adaptive ≤5 | 29.6–29.8 | 37.5–43.5 | 40.6–56.8 | 39.3–64.0 | — | 33.1–75.8 | — | — | 40.8–73.6 |
| DeepSeek-V4-Flash MXFP4/FP8 | 4 | 1M BF16 KV, 6 slots | DSpark adaptive ≤5 | 43.6–44.0 | 59.4–69.2 | 64.5–88.3 | 63.3–106.0 | — | 57.2–128.7 | — | — | 65.7–128.2 |

### Qwen 27B: MTP and DFlash2

| Model / weights | Nodes | Options | Default | Plain | MTP1 | MTP2 | MTP3 | DFlash2 fixed 7 | DFlash2 adaptive |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3.8-27B FP8 | 1 | DFlash2 drafter, FP8 head, 256K BF16 KV, 8 slots | DFlash2 adaptive ≤7 | 8.2 | 13.7–15.3 | 15.3–20.8 | 16.9–25.2 | 19.8–47.5 | 19.9–47.5 |
| Qwen3.8-27B FP8 | 2 | DFlash2 drafter, FP8 head, 256K BF16 KV, 8 slots | DFlash2 adaptive ≤7 | 15.0–15.3 | 25.5–28.5 | 28.4–38.8 | 31.1–45.8 | 33.0–84.2 | 33.3–82.3 |
| Qwen3.8-27B FP8 | 4 | DFlash2 drafter, FP8 head, 256K BF16 KV, 8 slots | DFlash2 adaptive ≤7 | 28.4–28.5 | 46.2–52.4 | 50.7–69.1 | 50.6–80.5 | 48.6–133.0 | 49.9–131.5 |
| Qwen3.8-27B NVFP4 | 1 | DFlash2 drafter, FP8 head, 1M FP8 KV, fp8 prefill attention, 8 slots | DFlash2 adaptive ≤7 | 10.8–10.9 | — | — | — | 25.1–59.4 | 24.9–59.9 |
| Qwen3.8-27B NVFP4 | 2 | DFlash2 drafter, FP8 head, 2M FP8 KV, fp8 prefill attention, 8 slots | DFlash2 adaptive ≤7 | 20.1–20.2 | — | — | — | 43.9–102.6 | 43.7–103.1 |
| Qwen3.8-27B NVFP4 | 4 | DFlash2 drafter, FP8 head, 2M FP8 KV, fp8 prefill attention, 8 slots | DFlash2 adaptive ≤7 | 36.2–36.3 | — | — | — | 65.8–173.1 | 68.3–175.2 |
| Qwen3.8-27B NVFP4 | 1 | DFlash2, YaRN 512K, 1,104K FP8 KV, 2 slots | DFlash2 adaptive ≤7 | 10.8–10.8 | — | — | — | 26.4–61.1 | 26.5–61.0 |
| Qwen3.8-27B NVFP4 | 1 | DFlash2, YaRN 768K, 1M FP8 KV, 2 slots | DFlash2 adaptive ≤7 | 10.7–10.8 | — | — | — | 26.4–60.9 | 26.4–60.9 |

### Ling 3.3 Flash DSpark

The [four-node template](../deploy/cluster_ling-3.3-flash_nvfp4_w4_dspark.example.json)
verifies 0, 3 or 5 proposals per pass. The fixed-depth control uses the
same BF16 drafter with `--no-mtp-schedule` so the target verifies all five.
Prompt hashes, generated text and token counts matched across modes
for all 15 C1 requests. Adaptive verification had the higher median in
each class. The largest relative gain was on chat, from 34.4 to 37.7
decode tokens/s.

| Model / weights | Nodes | Options | DSpark full 5 | DSpark adaptive |
| --- | --- | --- | --- | --- |
| Ling 3.3 Flash NVFP4 | 4 | 1M BF16 KV, 8 slots, DSpark adaptive 0/3/5 | 34.4–86.7 | 37.7–88.2 |

### MiniMax DSpark

MiniMax and guided Inkling both have eight slots. The C1 controls disable the native
drafter with `--no-mtp` or verify all seven proposals with
`--no-mtp-schedule`. The guided Inkling controls retain loop guidance.

| Model / weights | Nodes | Options | Default | Plain | DSpark full 7 | DSpark adaptive |
| --- | --- | --- | --- | --- | --- | --- |
| MiniMax-M3.1-Flash NVFP4/MXFP8 | 4 | native activations, DSpark adaptive 1/3/5/7, 2M NVFP4 KV, 8 slots | DSpark adaptive 1/3/5/7 | 22.1–22.2 | 23.5–46.0 | 30.0–51.4 |
| Inkling 2 Mini NVFP4/MXFP8 | 4 | loop guidance 0.3, native activations, DSpark adaptive 0–7, 1.3M BF16 KV, 8 slots | DSpark adaptive 0–7 | 74.3–74.5 | 82.7–167.1 | 100.0–172.7 |

Across the five classes the adaptive schedule achieved 1.36–2.32×
the plain decode rate on MiniMax and 1.34–2.32× on guided Inkling.

The MiniMax drafter always produces seven proposals from seven query rows
`[anchor, six masks]`, including the anchor prediction. Adaptive verification
chooses one, three, five or seven proposals; fresh slots verify all seven
until confidence is available. Under the template's automatic draft policy,
the schedule applies to greedy requests; sampled requests use full-seven
verification with rejection correction. Target and draft projections honor
native activations. See the [model card](model_cards/MiniMax-M3.1-Flash.md)
for precision boundaries and schedule settings.

The original DSpark timing remains withdrawn because it skipped the anchor
prediction and used BF16 projection inputs despite the native setting.
The new campaign measures the corrected implementation. The
[implementation record](minimax_m31_flash_plan.md) preserves the defect and
its validation history.

### Inkling 2 Mini DFlash2

The templates ship the DFlash2 draft model with eight slots and a scheduled
verify depth of zero to seven proposals. The three modes of a row use the
same executable, eight-slot configuration and five-class C1 sweep from the
campaign recorded above. The plain control uses `--no-dflash`. Full-seven
uses `--no-mtp-schedule`.

| Model / weights | Nodes | Options | Default | Plain | DFlash2 full 7 | DFlash2 adaptive |
| --- | --- | --- | --- | --- | --- | --- |
| Inkling 2 Mini NVFP4/MXFP8 | 1 | native activations, DFlash2 adaptive 0–7, 384K BF16 KV, 8 slots | DFlash2 adaptive 0–7 | 42.7–42.8 | 48.6–86.9 | 57.3–92.0 |
| Inkling 2 Mini NVFP4/MXFP8 | 2 | native activations, DFlash2 adaptive 0–7, 768K BF16 KV, 8 slots | DFlash2 adaptive 0–7 | 62.8–62.9 | 83.5–150.4 | 98.1–155.1 |
| Inkling 2 Mini NVFP4/MXFP8 | 4 | native activations, DFlash2 adaptive 0–7, 1.5M BF16 KV, 8 slots | DFlash2 adaptive 0–7 | 87.1–87.9 | 122.7–247.0 | 139.8–257.8 |

Compared with plain decoding, adaptive DFlash2 reached
1.34–2.15× on one node, 1.56–2.47× on two nodes and 1.60–2.96× on four.
See the [draft model notes](mtp.md#inkling-2-minis-draft-models)
for the schedule and its measured costs.

### Ergo DSpark

Both templates use Amazon's DSpark draft as a 4-bit EXL3 pack with four
slots and a scheduled verify depth of zero to seven proposals. Each row
uses one executable and the same five-class C1 sweep for all four modes.
The plain control uses `--no-dflash`. Full-seven uses `--no-mtp-schedule`.
The BF16 KV column keeps the schedule and stores the full-attention
layers' rows in BF16. To fit the FP8 pool's memory budget, it uses
`--kv-dtype bf16` with `--kv-capacity 372096` for v2 and
`--kv-capacity 304128` for v1.

| Model / weights | Nodes | Options | Default | Plain | DSpark full 7 | DSpark adaptive | DSpark adaptive, BF16 KV |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ergo EXL3 3.08 bpw v2 | 4 | DSpark adaptive 0–7, 590K FP8 KV, 4 slots | DSpark adaptive 0–7 | 25.2–25.5 | 24.2–61.2 | 31.7–62.1 | 33.7–60.0 |
| Ergo EXL3 3.08 bpw | 4 | 481K FP8 KV, 4 slots | DSpark adaptive 0–7 | 25.2–25.2 | 23.9–49.7 | 32.3–52.9 | 31.7–51.4 |

The v2 adaptive rate was 1.26–2.47× the plain rate across the
five prompt classes. On chat, plain decoding measured 25.2 tokens/s,
fixed seven measured 24.2 and adaptive verification measured
31.7. The BF16 KV pool seats about 63% as many tokens as FP8.
A different cache format can change the generated text and acceptance
rate. See [the model’s notes](ergo_plan.md) for the schedule.

<!-- END modes -->

## Quality and correctness

Both four-node NemoChonk Flash runs used eight slots and low reasoning
effort. Generated HumanEval programs ran in isolated Python containers
with networking disabled. The longest quality prompt had 438 tokens, below
the minimum pass size for fast prefill. See the [long-prompt precision checks](model_cards/NemoChonk-Flash-422B-A24B-Preview.md#fast-prefill)
for the effect of WY and MXFP8 on predictions and greedy answers.

Ling 3.3 Flash used eight slots and low reasoning effort. Generated
HumanEval programs ran in isolated Python containers with networking
disabled. All 152 HumanEval answers that finished within 2,048 tokens
passed. The other 12 used the full budget on reasoning. Eight of those
passed at 8,192 tokens. Of ten capped GSM8K answers, seven finished on
retry and six passed. All 100 schema extractions matched the source
records at the standard cap.

The three greedy Ling transcripts per class agreed in all five classes.
The 256-token isolation answer matched alone and alongside seven other
requests. Both launches kept DSpark enabled, so the plain comparison
column has a dash.

Hy4.1-flash used eight slots and its only positive reasoning effort,
`high`, for the 564 quality items. Generated HumanEval programs ran in
isolated Python containers with networking disabled. The transcript
checks kept adaptive DFly2.1 enabled throughout. All three repeats of
each class matched, and the 256-token answer to the isolation prompt
was identical alone and alongside seven other requests. The dash in
the plain comparison column marks an omitted run.

Token limits affected Hy4.1-flash's scores. On HumanEval, 84 of 85
answers that finished within 2,048 tokens passed. The other 79 responses
reached the cap, including 75 with no visible code. Of those 79, 37
passed at 8,192 tokens. GSM8K had 21 capped responses and extraction
had 29. The standard scores below include all items and exclude retries.

The December 21–22 NemoChonk Nano campaigns used eight concurrent requests
and low reasoning effort for quality. Generated HumanEval programs ran
in Python subprocesses with filesystem and system call restrictions.
Each template passed all nine API checks, all five plain versus drafted
transcript comparisons and the solo versus eight-client isolation check.

The December 21 Qwen4 campaigns used eight slots and ran generated
HumanEval programs in isolated containers. On each template, all 15
greedy transcripts matched between plain and shipped decode. The C1
and C8 isolation answers differed. Both answers matched their respective
December 10 results at `8ac256def446`, including the first difference
at character 401 on one node and 574 on two.

The December 20 Avifenesh campaigns used four concurrent requests on
two nodes and sixteen on four nodes. HumanEval programs ran in isolated
Python subprocesses with filesystem and system call restrictions.

The December 17 full campaign updates the 1214 scores, API checks and
transcripts. HumanEval gained three passes over December 16. GSM8K gained
two and lost one. Schema extraction remained at 100/100. Generated programs
ran in isolated containers. Deployments without a later quality run retain
their historical results under the original settings, including six slots
for native 1017.

| Evaluation setting | Value |
|---|---|
| HumanEval | All 164 problems; the maintained `serve_eval.py` preserves supplied helpers/imports and executes each returned code block against the tests in a Python subprocess with a 10-second timeout (`--allow-code-execution`) |
| GSM8K | First 300 test problems |
| Schema extraction | 100 deterministic records |
| Temperature | Zero |
| Concurrency | Deployment request-slot count |
| Output cap | 2,048 tokens; 512 for extraction |
| Retry beyond the cap | Since 2026-10-22 a response the server cut at the cap is asked once more at 8,192 tokens (`serve_eval.py --retry-max-tokens`). The score columns keep the standard-cap verdicts; the last column counts the retried responses that completed within the larger cap, and in parentheses how many of those passed — a model that reaches the right answer only with more tokens is reported, not hidden. Rows measured before the retry show "—" when they had capped responses |
| Reasoning effort | Low with thinking enabled, except high for Hy4.1-flash. None with thinking disabled |
| Retained evidence | Raw responses, execution errors, token-cap counts and the retries' replies |

| Model / weights | Nodes | Options | HumanEval | GSM8K | Schema extraction | Responses at token cap | Completed at the 8,192 retry (passed) |
|---|---|---|---|---|---|---|---|
| Ling 3.3 Flash NVFP4 | 4 | 1M BF16 KV, 8 slots, DSpark adaptive 0/3/5 | 152/164 | 289/300 | 100/100 | 22 | 15 (14 pass) |
| Hy4.1-flash BF12 | 4 | 256K BF16 KV, 8 slots, adaptive DFly2.1 ≤3 | 84/164 | 279/300 | 71/100 | 129 | 82 (77 pass) |
| NemoChonk Flash Preview MXFP4/BF16 | 4 | standard, 1M FP8 KV, 8 slots, adaptive MTP ≤7 | 163/164 | 297/300 | 100/100 | 1 | 1 (0 pass) |
| NemoChonk Flash Preview MXFP4/BF16 | 4 | fast (lossy WY + MXFP8), 1M FP8 KV, 8 slots, adaptive MTP ≤7 | 163/164 | 297/300 | 100/100 | 1 | 1 (0 pass) |
| NemoChonk Nano Preview MXFP4/MXFP8 | 1 | native activations, 1M FP8 KV, 8 slots, MTP 3 | 158/164 | 292/300 | 100/100 | 3 | 2 (1 pass) |
| NemoChonk Nano Preview MXFP4/MXFP8 | 2 | native activations, 1M FP8 KV, 8 slots, MTP 3 | 158/164 | 293/300 | 100/100 | 5 | 4 (3 pass) |
| NemoChonk Nano Preview MXFP4/MXFP8 | 4 | native activations, 1M FP8 KV, 8 slots, MTP 3 | 155/164 | 294/300 | 100/100 | 8 | 5 (4 pass) |
| MiniMax-M3.1-Flash NVFP4/MXFP8 | 4 | native activations, DSpark adaptive 1/3/5/7, 2M NVFP4 KV, 8 slots | 151/164 | 294/300 | 99/100 | 6 | 3 (3 pass) |
| GLM-5.3-Flash NVFP4/FP8 | 2 | 160K FP8 KV, 4 slots | 159/164 | 293/300 | 100/100 | 0 | 0 |
| GLM-5.3-Flash NVFP4/FP8 | 2 | 256K FP8 KV, 2 slots | 158/164 | 292/300 | 100/100 | 0 | 0 |
| GLM-5.3-Flash NVFP4/FP8 | 4 | 768K BF16 KV, 4 slots | 159/164 | 294/300 | 100/100 | 0 | 0 |
| GLM-5.3-Flash FP8 | 4 | 384K BF16 KV, 4 slots | 154/164 | 295/300 | 100/100 | 0 | 0 |
| Qwen3.8-Flash-Next NVFP4 | 1 | FP8 dense | 160/164 | 294/300 | 100/100 | 0 | 0 |
| Qwen3.8-Flash-Next NVFP4 | 1 | BF16 dense | 158/164 | 291/300 | 100/100 | 0 | 0 |
| Qwen3.8-Flash-Next NVFP4 | 2 | FP8 dense | 159/164 | 293/300 | 100/100 | 0 | 0 |
| Qwen3.8-Flash-Next NVFP4 | 2 | FP8 dense, YaRN 512K, 2 slots | 161/164 | 293/300 | 100/100 | 0 | 0 |
| Qwen3.8-Flash-Next FP8 | 2 | 256K BF16 KV, 4 slots | 160/164 | 292/300 | 100/100 | 0 | 0 |
| Qwen3.8-Flash-Next FP8 | 4 | 256K BF16 KV, 4 slots | 158/164 | 291/300 | 100/100 | 0 | 0 |
| Qwen3.8-Flash-Next AutoRound int4/int8 | 1 | 256K BF16 KV, 4 slots, MTP3 | 159/164 | 292/300 | 100/100 | 1 | — |
| Qwen3.8-Flash-Next AutoRound int4/int8 | 1 | 256K BF16 KV, 4 slots, MTP3, prefill optimizations on | 159/164 | 291/300 | 100/100 | 2 | — |
| Qwen3.8-Flash-Next NVFP4 (QAD) | 1 | MXFP8 dense, resident n-gram table, 128K BF16 KV, 4 slots | 161/164 | 297/300 | 100/100 | 1 | — |
| Qwen3.8-Flash-Next FP4-Local | 1 | MXFP8 dense, mapped n-gram table, 1M FP8 KV, 4 slots, MTP3 + lookup | 162/164 | 296/300 | 100/100 | 2 | — |
| GLM-5.3 int4/int8 | 4 | 120K BF16 KV | 159/164 | 292/300 | 100/100 | 0 | 0 |
| GLM-5.3 int4/int8 | 4 | 208K FP8 KV | 160/164 | 293/300 | 100/100 | 0 | 0 |
| GLM-5.3 NF4I8 H32 g128 | 4 | 272K FP8 KV | 157/164 | 294/300 | 100/100 | 0 | 0 |
| GLM-5.3 Mixed346 H32 A8 g128 | 4 | 272K FP8 KV | 157/164 | 291/300 | 100/100 | 0 | 0 |
| DeepSeek-V4.1-Flash MXFP4/FP8 | 4 | 128K compressed KV, 6 slots | 160/164 | 296/300 | 100/100 | 0 | 0 |
| DeepSeek-V4.1-Flash-1017 MXFP4/FP8 | 4 | 1M compressed KV, 6 slots | 157/164 | 295/300 | 100/100 | 4 | — |
| DeepSeek-V4.1-Flash-1214 MXFP4/FP8 | 4 | 1M compressed KV, 8 slots | 160/164 | 294/300 | 100/100 | 5 | 3 (2 pass) |
| DeepSeek-V4.1-Flash-1214 EXL3 2.8 bpw | 2 | 1M compressed KV, 4 slots | 157/164 | 291/300 | 100/100 | 7 | 5 (2 pass) |
| DeepSeek-V4.1-Flash-1214 EXL3 2.8 bpw | 4 | 1M compressed KV, 16 slots | 158/164 | 293/300 | 100/100 | 8 | 5 (4 pass) |
| DeepSeek-V4.1-Flash-1017 EXL3 3.5bpw | 4 | 1M compressed KV, 16 slots | 160/164 | 295/300 | 100/100 | 6 | 5 (3 pass) |
| DeepSeek-V4-Flash MXFP4/FP8 | 2 | 1M BF16 KV, 4 slots | 141/164 | 295/300 | 100/100 | 0 | 0 |
| DeepSeek-V4-Flash MXFP4/FP8 | 4 | 1M BF16 KV, 6 slots | 139/164 | 296/300 | 100/100 | 0 | 0 |
| MiMo-V2.6-Flash MXFP4/FP8 | 2 | 128K BF16 KV, 4 slots | 154/164 | 295/300 | 100/100 | 0 | 0 |
| MiMo-V2.6-Flash MXFP4/FP8 | 2 | 256K FP8 KV, 4 slots | 153/164 | 294/300 | 100/100 | 0 | 0 |
| MiMo-V2.6-Flash MXFP4/FP8 | 4 | 128K BF16 KV, 4 slots | 154/164 | 294/300 | 100/100 | 0 | 0 |
| Qwen3.8-27B FP8 | 1 | DFlash2 drafter, FP8 head, native activations, 768K FP8 KV, fp8 prefill attention, 8 slots | 159/164 | 295/300 | 100/100 | 4 | — |
| Qwen3.8-27B NVFP4 | 1 | DFlash2 drafter, FP8 head, 1M FP8 KV, fp8 prefill attention, 8 slots | 158/164 | 295/300 | 100/100 | 4 | — |
| Qwen3.8-27B FP8 | 2 | DFlash2 drafter, FP8 head, native activations, 2M FP8 KV, fp8 prefill attention, 8 slots | 160/164 | 295/300 | 100/100 | 3 | — |
| Qwen3.8-27B NVFP4 | 2 | DFlash2 drafter, FP8 head, 2M FP8 KV, fp8 prefill attention, 8 slots | 159/164 | 295/300 | 100/100 | 4 | — |
| Qwen3.8-27B FP8 | 4 | DFlash2 drafter, FP8 head, native activations, 2M FP8 KV, fp8 prefill attention, 8 slots | 157/164 | 295/300 | 100/100 | 5 | — |
| Qwen3.8-27B NVFP4 | 4 | DFlash2 drafter, FP8 head, 2M FP8 KV, fp8 prefill attention, 8 slots | 160/164 | 293/300 | 100/100 | 4 | — |
| Flint FP8/NVFP4 | 1 | 512K BF16 KV, 8 slots | 137/164 | 255/300 | 94/100 | 73 | 65 (60 pass) |
| Flint FP8/NVFP4 | 2 | 512K BF16 KV, 8 slots | 133/164 | 257/300 | 96/100 | 77 | 63 (55 pass) |
| Flint FP8/NVFP4 | 4 | 512K BF16 KV, 8 slots | 137/164 | 255/300 | 100/100 | 72 | 59 (53 pass) |
| Inkling 2 Mini NVFP4/MXFP8 | 1 | native activations, DFlash2 adaptive 0–7, 384K BF16 KV, 8 slots | 159/164 | 292/300 | 100/100 | 4 | 3 (3 pass) |
| Inkling 2 Mini NVFP4/MXFP8 | 2 | native activations, DFlash2 adaptive 0–7, 768K BF16 KV, 8 slots | 160/164 | 292/300 | 100/100 | 5 | 4 (4 pass) |
| Inkling 2 Mini NVFP4/MXFP8 | 4 | native activations, DFlash2 adaptive 0–7, 1.5M BF16 KV, 8 slots | 155/164 | 294/300 | 100/100 | 5 | 4 (4 pass) |
| Inkling 2 Mini NVFP4/MXFP8 | 4 | loop guidance 0.3, native activations, DSpark adaptive 0–7, 1.3M BF16 KV, 8 slots | 158/164 | 291/300 | 100/100 | 4 | 4 (3 pass) |
| Ergo EXL3 3.08 bpw v2 | 4 | DSpark adaptive 0–7, 590K FP8 KV, 4 slots | 153/164 | 293/300 | 100/100 | 14 | 13 (12 pass) |
| Ergo EXL3 3.08 bpw | 4 | DSpark adaptive 0–7, 481K FP8 KV, 4 slots | 152/164 | 295/300 | 100/100 | 13 | 12 (11 pass) |
| Qwen4-35B-A3B FP8 | 1 | FP8 dense and head, mapped n-gram table, 1M FP8 KV, 8 slots, MTP2 | 151/164 | 293/300 | 100/100 | 3 | 3 (1 pass) |
| Qwen4-35B-A3B FP8 | 2 | BF16 dense, resident n-gram table, 1M BF16 KV, 8 slots, MTP3 | 155/164 | 296/300 | 100/100 | 6 | 6 (4 pass) |

Swift 1.5 received a smaller serving smoke evaluation on 2026-10-17 using
the two-node configuration above: 19/20 GSM8K problems and 20/20 schema
extraction records passed. `scripts/serve_eval.py` used temperature zero,
concurrency 4, low reasoning effort and output caps of 2,048 tokens for
GSM8K and 512 for extraction; none of the 40 responses were truncated.
This is not a full quality campaign or
a matched comparison with the original Qwen checkpoint; HumanEval was not run.

The Flint FP8/NVFP4 rows (2026-10-22) are the first measured with the retry
beyond the cap. The model thinks at length under the eval's low reasoning
effort (its template reads no effort control): a median 575 thinking tokens
on the HumanEval problems it finished. On the one-node leg 26 HumanEval
problems and 43 GSM8K problems reached the 2,048-token cap while still
thinking, and four extraction records the 512-token one; asked once more
at 8,192 tokens, 24 of the 26 HumanEval problems completed and 23 passed,
37 of the 43 GSM8K problems completed and 33 passed, and all four
extraction records completed and passed — the standard-cap scores stand as
tabled, the last column carries the retry. The two- and four-node legs
differ from it by a few items in each direction (the tensor-parallel split
reorders every projection's reduction, and the long-thinking items near a
greedy tie resolve differently); each row carries its own counts. The two
remaining one-node extraction misses are the model's: on
the two "Oona" records its reasoning drafts the email as `ona.…` one line
after reading `oona.…` correctly, with and without the grammar (the
tokenizer is byte-exact with the reference on those sentences), and one of
the two passes when asked alone — Flint's batched greedy text differs from
its solo text (the transcript table's isolation column), the bf16
accumulation sites reassociating across batch rows. Both pass on the
four-node leg (100/100), whose tensor-parallel split reorders the same
sums again. An earlier run of the
same template counted answers the scorer salvaged from thinking text that
leaked into content (HumanEval 145, GSM8K 276): that was the model-opened
`<think>` defect fixed in `b3f9b538`, and those numbers are not tabled.

Both Ergo rows use low reasoning effort with thinking enabled and a JSON
schema for extraction. On v2, all eleven HumanEval misses hit the 2,048-token
cap. Ten completed and passed on retry. Three GSM8K responses hit the cap,
all three completed on retry and two passed. The v2 run executed generated
HumanEval programs in isolated Python processes with filesystem and network
restrictions. On v1, twelve HumanEval items and one GSM8K item hit the
standard cap. Twelve completed on retry and eleven passed. The scores in
the table count only the first attempt.

The Inkling 2 Mini rows ran at the eval's low reasoning effort, which the
template writes into the prompt as its thinking level. Four or five items a
row reached a standard cap while the model was still thinking, and 11 of
those 14 completed at the retry cap, all eleven correct. The three rows differ
by a few items in each direction because the tensor-parallel split reorders
every projection's sums. The solo and batched greedy texts differ for a
related reason: a pass that holds several requests' rows takes its sums in
another order than a request decoding alone, and the native recipe's
quantizers can turn a last-place difference into another block scale. One
request's own rows keep the order of a plain step, which is why its text is
the same with and without the draft model.

The FP4-Local HumanEval result is 162/164 after rechecking all 164 unchanged
saved answers with the scorer fix in `9b7439b5`. The original scorer reported
161/164: it discarded the supplied `encode_cyclic` helper when the answer
contained the complete requested `decode_cyclic` function, falsely failing
HumanEval/38. That is the only changed verdict; original scores and answers
are retained in the run records. Older rows have not been re-scored. The two
remaining failures are an output-cap truncation and an incorrect answer.

The Qwen3.8-Flash-Next QAD row's and the six Qwen3.8-27B rows' HumanEval ran each returned code block in a local subprocess with a 10 s timeout (`scripts/serve_eval.py`, 2026-10-14), not in a network-disabled container; their truncated responses are the cap column.

DeepSeek-V4's strict HumanEval scores count responses with unclosed code fences as failures. Executing those open blocks raises the two-node score to 153/164 and the four-node score to 152/164. Plain decoding produces the same answers; the checkpoint's reference implementation also prefers end-of-sequence at that position.

| Model / weights | Nodes | Options | Rank checks passed | Plain/default greedy match | Solo/batched greedy text |
|---|---|---|---|---|---|
| Muse Glimmer 1.5 30B NVFP4 | 1 | native activations, DFlash2 fixed 7, 512K BF16 KV, 8 slots | — | 5/5 classes | identical |
| Muse Glimmer 1.5 30B NVFP4 | 2 | native activations, DFlash2 fixed 7, 512K BF16 KV, 8 slots | — | 5/5 classes | identical |
| Muse Glimmer 1.5 30B NVFP4 | 4 | native activations, DFlash2 adaptive 1–7, 512K BF16 KV, 8 slots | — | 5/5 classes | identical |
| GLM-5.4 Xylolabs EXL3 3.0 bpw | 4 | 80K FP8 KV, 8 slots, adaptive DFlash2 ≤7 | 9/9 | 5/5 classes | identical |
| GLM-5.4 HawkBearPig EXL3 4.00 bpw v2 | 4 | 80K FP8 KV, 8 slots, adaptive DFlash2 ≤7 | 9/9 | 5/5 classes | identical |
| GLM-5.4 HawkBearPig EXL3 4.00 bpw v2 | 4 | 80K FP8 KV, 8 slots, plain | 9/9 | — | identical |
| Ling 3.3 Flash NVFP4 | 4 | 1M BF16 KV, 8 slots, DSpark adaptive 0/3/5 | 9/9 | — | identical |
| Hy4.1-flash BF12 | 4 | 256K BF16 KV, 8 slots, adaptive DFly2.1 ≤3 | 9/9 | — | identical |
| NemoChonk Flash Preview MXFP4/BF16 | 4 | standard, 1M FP8 KV, 8 slots, adaptive MTP ≤7 | 9/9 | 5/5 classes | identical |
| NemoChonk Flash Preview MXFP4/BF16 | 4 | fast (lossy WY + MXFP8), 1M FP8 KV, 8 slots, adaptive MTP ≤7 | 9/9 | 5/5 classes | identical |
| NemoChonk Nano Preview MXFP4/MXFP8 | 1 | native activations, 1M FP8 KV, 8 slots, MTP 3 | 9/9 | 5/5 classes | identical |
| NemoChonk Nano Preview MXFP4/MXFP8 | 2 | native activations, 1M FP8 KV, 8 slots, MTP 3 | 9/9 | 5/5 classes | identical |
| NemoChonk Nano Preview MXFP4/MXFP8 | 4 | native activations, 1M FP8 KV, 8 slots, MTP 3 | 9/9 | 5/5 classes | identical |
| MiniMax-M3.1-Flash NVFP4/MXFP8 | 4 | native activations, DSpark adaptive 1/3/5/7, 2M NVFP4 KV, 8 slots | 9/9 | 5/5 classes | identical |
| GLM-5.3-Flash NVFP4/FP8 | 2 | 160K FP8 KV, 4 slots | 9/9 | 5/5 classes | identical |
| GLM-5.3-Flash NVFP4/FP8 | 2 | 256K FP8 KV, 2 slots | 3/3 | 5/5 classes | identical |
| GLM-5.3-Flash NVFP4/FP8 | 4 | 768K BF16 KV, 4 slots | 9/9 | 5/5 classes | identical |
| GLM-5.3-Flash FP8 | 4 | 384K BF16 KV, 4 slots | 4/4 | 5/5 classes | different |
| Qwen3.8-Flash-Next NVFP4 | 1 | FP8 dense | 4/4 | 5/5 classes | identical |
| Qwen3.8-Flash-Next NVFP4 | 1 | BF16 dense | 4/4 | 5/5 classes | different |
| Qwen3.8-Flash-Next NVFP4 | 2 | FP8 dense | 4/4 | 5/5 classes | different |
| Qwen3.8-Flash-Next NVFP4 | 2 | FP8 dense, YaRN 512K, 2 slots | 5/5 | 5/5 classes | identical |
| Qwen3.8-Flash-Next FP8 | 2 | 256K BF16 KV, 4 slots | 4/4 | 5/5 classes | different |
| Qwen3.8-Flash-Next FP8 | 4 | 256K BF16 KV, 4 slots | 4/4 | 5/5 classes | different |
| Qwen3.8-Flash-Next AutoRound int4/int8 | 1 | 256K BF16 KV, 4 slots, MTP3 | 5/5 | 5/5 classes | different |
| Qwen3.8-Flash-Next NVFP4 (QAD) | 1 | MXFP8 dense, resident n-gram table, 128K BF16 KV, 4 slots | 5/5 | 5/5 classes | different |
| Qwen3.8-Flash-Next FP4-Local | 1 | MXFP8 dense, mapped n-gram table, 1M FP8 KV, 4 slots, MTP3 + lookup | 9/9 | 5/5 classes | different |
| GLM-5.3 int4/int8 | 4 | 120K BF16 KV | 4/4 | 5/5 classes | identical |
| GLM-5.3 int4/int8 | 4 | 208K FP8 KV | 3/3 | 5/5 classes | identical |
| DeepSeek-V4.1-Flash MXFP4/FP8 | 4 | 128K compressed KV, 6 slots | 5/5 | 5/5 classes | identical |
| DeepSeek-V4.1-Flash-1017 MXFP4/FP8 | 4 | 1M compressed KV, 6 slots | 9/9 | 5/5 classes | identical |
| DeepSeek-V4.1-Flash-1214 MXFP4/FP8 | 4 | 1M compressed KV, 8 slots | 9/9 | 5/5 classes | identical |
| DeepSeek-V4.1-Flash-1214 EXL3 2.8 bpw | 2 | 1M compressed KV, 4 slots | 9/9 | 5/5 classes | identical |
| DeepSeek-V4.1-Flash-1214 EXL3 2.8 bpw | 4 | 1M compressed KV, 16 slots | 9/9 | 5/5 classes | identical |
| DeepSeek-V4.1-Flash-1017 EXL3 3.5bpw | 4 | 1M compressed KV, 16 slots | 9/9 | 5/5 classes | identical |
| DeepSeek-V4-Flash MXFP4/FP8 | 2 | 1M BF16 KV, 4 slots | 6/6 | 5/5 classes | identical |
| DeepSeek-V4-Flash MXFP4/FP8 | 4 | 1M BF16 KV, 6 slots | 6/6 | 5/5 classes | identical |
| MiMo-V2.6-Flash MXFP4/FP8 | 2 | 128K BF16 KV, 4 slots | 3/3 | 5/5 classes | identical |
| MiMo-V2.6-Flash MXFP4/FP8 | 2 | 256K FP8 KV, 4 slots | 4/4 | 5/5 classes | identical |
| MiMo-V2.6-Flash MXFP4/FP8 | 4 | 128K BF16 KV, 4 slots | 4/4 | 5/5 classes | identical |
| Qwen3.8-27B FP8 | 1 | DFlash2 drafter, FP8 head, native activations, 768K FP8 KV, fp8 prefill attention, 8 slots | 9/9 | 5/5 classes | identical |
| Qwen3.8-27B NVFP4 | 1 | DFlash2 drafter, FP8 head, 1M FP8 KV, fp8 prefill attention, 8 slots | 9/9 | 5/5 classes | identical |
| Qwen3.8-27B FP8 | 2 | DFlash2 drafter, FP8 head, native activations, 2M FP8 KV, fp8 prefill attention, 8 slots | 9/9 | 5/5 classes | identical |
| Qwen3.8-27B NVFP4 | 2 | DFlash2 drafter, FP8 head, 2M FP8 KV, fp8 prefill attention, 8 slots | 9/9 | 5/5 classes | identical |
| Qwen3.8-27B FP8 | 4 | DFlash2 drafter, FP8 head, native activations, 2M FP8 KV, fp8 prefill attention, 8 slots | 9/9 | 5/5 classes | identical |
| Qwen3.8-27B NVFP4 | 4 | DFlash2 drafter, FP8 head, 2M FP8 KV, fp8 prefill attention, 8 slots | 9/9 | 5/5 classes | identical |
| Flint FP8/NVFP4 | 1 | 512K BF16 KV, 8 slots | 9/9 | — | different |
| Flint FP8/NVFP4 | 2 | 512K BF16 KV, 8 slots | 9/9 | — | different |
| Flint FP8/NVFP4 | 4 | 512K BF16 KV, 8 slots | 9/9 | — | different |
| Inkling 2 Mini NVFP4/MXFP8 | 1 | native activations, DFlash2 adaptive 0–7, 384K BF16 KV, 8 slots | 9/9 | 5/5 classes | different |
| Inkling 2 Mini NVFP4/MXFP8 | 2 | native activations, DFlash2 adaptive 0–7, 768K BF16 KV, 8 slots | 9/9 | 5/5 classes | different |
| Inkling 2 Mini NVFP4/MXFP8 | 4 | native activations, DFlash2 adaptive 0–7, 1.5M BF16 KV, 8 slots | 9/9 | 5/5 classes | different |
| Inkling 2 Mini NVFP4/MXFP8 | 4 | loop guidance 0.3, native activations, DSpark adaptive 0–7, 1.3M BF16 KV, 8 slots | 9/9 | 5/5 classes | different |
| Ergo EXL3 3.08 bpw v2 | 4 | DSpark adaptive 0–7, 590K FP8 KV, 4 slots | 9/9 | 5/5 classes | identical |
| Ergo EXL3 3.08 bpw | 4 | DSpark adaptive 0–7, 481K FP8 KV, 4 slots | 9/9 | 5/5 classes | identical |
| Qwen4-35B-A3B FP8 | 1 | FP8 dense and head, mapped n-gram table, 1M FP8 KV, 8 slots, MTP2 | 9/9 | 5/5 classes | different |
| Qwen4-35B-A3B FP8 | 2 | BF16 dense, resident n-gram table, 1M BF16 KV, 8 slots, MTP3 | 9/9 | 5/5 classes | different |

| Check | What it establishes |
|---|---|
| Rank operation streams | Ranks executed matching operation sequences; this does not establish numerical equality or request isolation |
| Plain/default greedy match | All three repetitions in both modes produced identical text and token counts for a class |
| Solo/batched greedy text | Exact transcript agreement for the recorded workload; floating-point reduction order can change with batch shape |

Recorded operation streams matched for 54/54 launches in the original campaign, 11/11 in MiMo, 12/12 in DeepSeek-V4, 8/8 in the 2026-10-17/18 Qwen3.8-27B refresh, 2/2 in the 2026-10-18 DeepSeek-V4.1-Flash-1017 set, 7/7 in the 2026-10-23 DeepSeek-V4.1-Flash-1017 EXL3 3.5bpw set (the template, its plain boot and the five mode boots), and 4/4 in the 2026-11-05 MiniMax adaptive set (the template, its plain transcript boot and two timing controls). Single-node launches have only one stream.

Later checks do not replace the historical verdicts above.

| Follow-up | Setting / workload | Recorded result |
|---|---|---|
| Qwen 27B, 2026-10-05 | Other clients join an existing request; one, two and four nodes | Matched the solo requests. |
| Qwen 27B, simultaneous starts | Pinned cuBLASLt algorithm | Prompts above 128 tokens matched across prefill groups |
| Qwen 27B, shorter prompts | `prefill_group=false` | Also covers the shorter prompts; prefill grouping explained the remaining simultaneous-start differences |
| GLM Flash NVFP4/FP8, four nodes | Original dispatch settings | Solo and C2 matched; C3/C4 diverged. |
| GLM Flash NVFP4/FP8, four nodes | `DGPP_DENSE_GEMV_ROWS=8` or `256` | Tested C1–C4 responses matched solo, supporting kernel dispatch as the cause. This does not establish isolation for every workload. [Issue #32](https://github.com/HawkBearPig/dgpp/issues/32) |
| Qwen3.8-Flash-Next QAD, 2026-10-14 | `timed_load --isolation 4` on one node with this build, then the NVIDIA NVFP4 export's one-node template on the same binary | Both exports' solo and batched transcripts diverged at a near-tie (the QAD export at character 173, the NVIDIA export at 149); the batch-shape dependence belongs to the build, not to the export's formats |
| Qwen3.8-Flash-Next FP4-Local, 2026-10-21 | Shipped one-node template at `7c3086939006`, solo versus three concurrent neighbors | Solo/batched text differed at character 161. Repeated C1 transcripts and plain/default decode matched in all five classes. The new long-context QSA traversal is inactive for this short-prompt probe. |
| GLM-4.7 | Excluded at the user's earlier request | Cold-prefill failures and node recoveries occurred; the cause was not established |

## Long context

Decode uses the default mode listed in the configuration table. Speculative acceptance and adaptive draft depth affect both decode latency and token throughput.

Full GLM-5.3's remaining long-context decode cost and cold-prefill runtime are tracked in [issue #96](https://github.com/HawkBearPig/dgpp/issues/96), with the measured configuration and profiling plan.

One row per model/quantization and deployment configuration. **Context length (limit)** is the server's advertised per-request limit, including prompt and output; it can be lower than the model's architectural limit because of the configured KV pool.

| Checkpoint family | Declared context limit | Extension used in this matrix |
|---|---|---|
| Ling 3.3 Flash | 1,048,576 tokens | None |
| Hy4.1-flash | 1,048,576 tokens | None. The four-node template reserves 262,144 positions. |
| NemoChonk Flash 422B A24B Preview | 1,048,576 tokens | None |
| NemoChonk Nano 95B A7B Preview | 1,048,576 tokens | None |
| Muse Glimmer 1.5 30B | 1,048,576 tokens | None. The examples share 524,288 positions. |
| GLM-5.3 and GLM-5.3-Flash | 1,048,576 tokens | None |
| Ergo EXL3 3.08 bpw v1 and v2 | 1,048,576 tokens | None |
| DeepSeek-V4 and DeepSeek-V4.1 Flash | 1,048,576 tokens | Checkpoint's YaRN settings |
| MiMo-V2.6-Flash | 1,048,576 tokens | None |
| Qwen3.8 Flash-Next and 27B | 262,144 for the base FP8 and 27B configurations | Flash-Next FP4-Local advertises 1,048,576 tokens. The separate 27B YaRN templates extend to 524,288 or 786,432 tokens. The context sweep stops at 512K. |

Limits reflect the checkpoint configurations used for these measurements. A larger shared KV pool alone does not extend a model's positional range.

| Column / label | Definition |
|---|---|
| 0 context | Minimal parcel prompt, at most 256 input tokens; not a literal empty KV cache |
| 32K / 64K / 128K / 256K / 512K | Initial prompt-length buckets, K = 1,024. Actual inputs are within 1,024 tokens below the label, reserving room for the chat wrapper and 256 output tokens |
| Decode ms/pass | Median engine time per decode pass across three C1 requests |
| Engine tok/s | Median output rate over engine decode time at that context |
| Cold prefill (s), 32K | Engine prefill time for the first uncached 32K-bucket request; timings for all lengths are in the following table |
| Limit | Bucket exceeds this deployment's request limit |

Context grows as the request generates output. These measure timing; retrieval accuracy is evaluated separately.

The original matrix refresh fixed the three bottlenecks below. The completion campaign reran every context bucket affected by the later idle-budget, FP4-conversion and MiMo-dispatch fixes. These parcel-document timings use different prompts from the serving table's GSM8K probes. Other retained paths were unchanged by those fixes.

| Affected path | Bottleneck | Investigation |
|---|---|---|
| GLM DSA selection | Repeated top-k sorting at long contexts | Selection scaling |
| Full GLM DSA scoring | Materializing and rereading per-head scores | Score fusion |
| DeepSeek-V4.1 CSA2 prefill | Query tiles sized for maximum KV capacity, underusing workspace at shorter contexts | Query batching |

| Added configuration / capacity check | Validation |
|---|---|
| GLM Flash FP8, four nodes | 512K KV pool with a 2 GiB prefix cache; all measurements completed with zero serving-process swap |
| DeepSeek-V4.1, four nodes | 1M KV pool, six slots and a 14 GiB prefix cache; all serving, decode-mode and context measurements completed with zero serving-process swap |
| MiMo, four nodes | 1M BF16 KV pool; all serving, decode-mode and context measurements completed with zero process and cgroup swap on every rank |
| Full GLM-5.3 int4/int8, four nodes, 256K FP8 KV | Normal startup refused 112.27 GiB + 4 GiB reserve against 115.58 GiB available. No benchmark requests ran. The preliminary plan omitted allocations made earlier in normal startup. |
| Full GLM-5.3 int4/int8, four nodes, 256K FP4 KV | Replaces the unmeasured FP8 case; planned allocation is 4.32 GiB lower. Eight slots, 1.5 GiB prefix-cache budget and 4 GiB reserve are unchanged. All serving, decode-mode and context measurements completed with zero serving-process swap |
| Full GLM-5.3 int4/int8, four nodes, 512K | Memory plan rejected: 125.53 GiB with FP8 KV or 116.89 GiB with FP4 KV, plus 4 GiB headroom, against 116.7 GiB available. The measured rows retain smaller pools. |

Ling 3.3 Flash used the server's default thinking mode for context
timing. At 32K through 512K all 256 output tokens per request were
reasoning tokens. Both repeats at each of these lengths reused all
but seven input tokens. The 512K prompt contained 523,766 tokens.
The measurements cover engine speed through 512K. The 1M limit is
the advertised capacity.

On Muse Glimmer, a 512K request reserves nearly the entire KV pool.
The scheduler bypassed the prefix cache for all three repetitions on
each deployment. The 512K prefill cell uses the first request, as at
the other lengths. Decode rates exclude prefill throughout.

<!-- BEGIN context -->

| Model / weights | Nodes | Options | Context length (limit) | Cold prefill (s), 32K | Decode ms/pass (0) | Engine tok/s (0) | Decode ms/pass (32K) | Engine tok/s (32K) | Decode ms/pass (64K) | Engine tok/s (64K) | Decode ms/pass (128K) | Engine tok/s (128K) | Decode ms/pass (256K) | Engine tok/s (256K) | Decode ms/pass (512K) | Engine tok/s (512K) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Muse Glimmer 1.5 30B NVFP4 | 1 | native activations, DFlash2 fixed 7, 512K BF16 KV, 8 slots | 524,288 | 19.271 | 89.74 | 48.2 | 103.34 | 43.3 | 116.55 | 35.9 | 139.22 | 31.7 | 187.08 | 22.7 | 276.09 | 15.4 |
| Muse Glimmer 1.5 30B NVFP4 | 2 | native activations, DFlash2 fixed 7, 512K BF16 KV, 8 slots | 524,288 | 13.759 | 52.68 | 103.0 | 59.80 | 76.4 | 66.90 | 63.6 | 80.97 | 50.0 | 108.38 | 38.6 | 161.58 | 25.1 |
| Muse Glimmer 1.5 30B NVFP4 | 4 | native activations, DFlash2 adaptive 1–7, 512K BF16 KV, 8 slots | 524,288 | 10.156 | 30.25 | 172.1 | 35.31 | 133.7 | 39.64 | 108.8 | 48.88 | 74.7 | 66.76 | 63.7 | 99.05 | 42.9 |
| GLM-5.4 Xylolabs EXL3 3.0 bpw | 4 | 80K FP8 KV, 8 slots, adaptive DFlash2 ≤7 | 81,920 | 89.286 | 127.78 | 58.7 | 131.98 | 42.0 | 110.58 | 31.2 | Limit | Limit | Limit | Limit | Limit | Limit |
| GLM-5.4 HawkBearPig EXL3 4.00 bpw v2 | 4 | 80K FP8 KV, 8 slots, adaptive DFlash2 ≤7 | 81,920 | 105.537 | 153.92 | 48.7 | 155.44 | 35.9 | 164.45 | 33.7 | Limit | Limit | Limit | Limit | Limit | Limit |
| GLM-5.4 HawkBearPig EXL3 4.00 bpw v2 | 4 | 80K FP8 KV, 8 slots, plain | 81,920 | 105.652 | 60.00 | 16.7 | 62.99 | 15.9 | 64.58 | 15.5 | Limit | Limit | Limit | Limit | Limit | Limit |
| Ling 3.3 Flash NVFP4 | 4 | 1M BF16 KV, 8 slots, DSpark adaptive 0/3/5 | 1,048,576 | 21.966 | 60.64 | 60.6 | 69.63 | 76.3 | 69.76 | 70.3 | 70.27 | 71.2 | 75.21 | 69.2 | 74.91 | 68.1 |
| Hy4.1-flash BF12 | 4 | 256K BF16 KV, 8 slots, adaptive DFly2.1 ≤3 | 262,144 | 12.898 | 35.78 | 67.9 | 36.57 | 64.0 | 37.97 | 63.4 | 38.98 | 67.4 | 40.43 | 59.5 | Limit | Limit |
| NemoChonk Flash Preview MXFP4/BF16 | 4 | standard, 1M FP8 KV, 8 slots, adaptive MTP ≤7 | 1,048,576 | 10.700 | 50.34 | 53.9 | 56.82 | 56.8 | 57.13 | 55.8 | 61.00 | 49.7 | 54.07 | 52.4 | 57.15 | 49.0 |
| NemoChonk Flash Preview MXFP4/BF16 | 4 | fast (lossy WY + MXFP8), 1M FP8 KV, 8 slots, adaptive MTP ≤7 | 1,048,576 | 9.748 | 50.10 | 53.9 | 58.81 | 57.3 | 57.24 | 56.4 | 56.25 | 51.5 | 54.35 | 50.4 | 57.31 | 46.8 |
| NemoChonk Nano Preview MXFP4/MXFP8 | 1 | native activations, 1M FP8 KV, 8 slots, MTP 3 | 1,048,576 | 8.600 | 48.62 | 56.4 | 50.34 | 48.2 | 50.57 | 48.5 | 51.38 | 47.7 | 53.64 | 54.6 | 56.71 | 52.9 |
| NemoChonk Nano Preview MXFP4/MXFP8 | 2 | native activations, 1M FP8 KV, 8 slots, MTP 3 | 1,048,576 | 6.236 | 29.06 | 88.6 | 30.44 | 83.8 | 30.76 | 80.5 | 31.51 | 86.1 | 34.60 | 87.7 | 36.67 | 81.8 |
| NemoChonk Nano Preview MXFP4/MXFP8 | 4 | native activations, 1M FP8 KV, 8 slots, MTP 3 | 1,048,576 | 5.050 | 17.10 | 152.1 | 18.24 | 135.7 | 18.64 | 129.1 | 19.36 | 127.9 | 21.10 | 137.4 | 24.25 | 128.3 |
| MiniMax-M3.1-Flash NVFP4/MXFP8 | 4 | native activations, DSpark adaptive 1/3/5/7, 2M NVFP4 KV, 8 slots | 1,048,576 | 27.461 | 89.17 | 84.1 | 100.91 | 57.4 | 101.65 | 52.1 | 115.10 | 47.1 | 137.17 | 40.4 | 173.27 | 32.0 |
| GLM-5.3-Flash NVFP4/FP8 | 2 | 160K FP8 KV, 4 slots | 163,840 | 29.145 | 60.45 | 41.8 | 62.69 | 39.1 | 62.85 | 37.6 | 63.22 | 38.8 | Limit | Limit | Limit | Limit |
| GLM-5.3-Flash NVFP4/FP8 | 2 | 256K FP8 KV, 2 slots | 262,144 | 33.915 | 55.09 | 34.0 | 57.24 | 34.3 | 58.80 | 33.4 | 59.63 | 32.6 | 62.62 | 31.3 | Limit | Limit |
| GLM-5.3-Flash NVFP4/FP8 | 4 | 768K BF16 KV, 4 slots | 786,432 | 19.483 | 34.60 | 71.5 | 36.10 | 67.3 | 36.34 | 65.0 | 36.86 | 67.2 | 38.00 | 65.1 | 39.67 | 61.8 |
| GLM-5.3-Flash FP8 | 4 | 384K BF16 KV, 4 slots | 393,216 | 24.243 | 38.49 | 47.3 | 40.43 | 48.5 | 41.25 | 47.9 | 42.83 | 45.8 | 46.07 | 41.9 | Limit | Limit |
| GLM-5.3-Flash FP8 | 4 | 512K BF16 KV, 4 slots, 2 GiB prefix cache | 524,288 | 24.234 | 38.40 | 48.5 | 40.35 | 48.6 | 41.89 | 46.1 | 43.00 | 45.6 | 46.02 | 42.3 | 52.26 | 37.8 |
| Qwen3.8-Flash-Next NVFP4 | 1 | FP8 dense | 262,144 | 18.241 | 40.53 | 45.6 | 42.73 | 42.0 | 43.12 | 43.2 | 43.97 | 42.0 | 45.65 | 39.1 | Limit | Limit |
| Qwen3.8-Flash-Next NVFP4 | 1 | BF16 dense | 262,144 | 17.776 | 52.62 | 34.4 | 54.78 | 33.5 | 55.24 | 33.2 | 57.01 | 33.1 | 58.08 | 31.4 | Limit | Limit |
| Qwen3.8-Flash-Next NVFP4 | 2 | FP8 dense | 262,144 | 30.420 | 27.13 | 69.6 | 28.38 | 66.1 | 28.70 | 62.6 | 29.93 | 59.6 | 31.54 | 59.0 | Limit | Limit |
| Qwen3.8-Flash-Next NVFP4 | 2 | FP8 dense, YaRN 512K, 2 slots | 524,288 | 30.052 | 26.43 | 70.4 | 28.12 | 65.2 | 28.46 | 65.4 | 29.46 | 61.8 | 31.35 | 58.9 | 37.12 | 49.8 |
| Qwen3.8-Flash-Next NVFP4 (RadixArk) | 1 | FP8 dense, 256K BF16 KV, 4 slots, MTP2 | 262,144 | 19.703 | 48.77 | 51.3 | 50.94 | 48.6 | 51.55 | 48.5 | 52.85 | 47.3 | 54.87 | 47.9 | Limit | Limit |
| Qwen3.8-Flash-Next NVFP4 (RadixArk) | 2 | FP8 dense, 512K BF16 KV, 4 slots, MTP4 | 262,144 | 30.213 | 47.52 | 70.6 | 50.32 | 68.5 | 50.89 | 80.8 | 52.28 | 70.7 | 54.80 | 62.9 | Limit | Limit |
| Qwen3.8-Flash-Next FP8 | 2 | 256K BF16 KV, 4 slots, MTP3 | 262,144 | 14.073 | 44.34 | 78.8 | 46.82 | 61.9 | 47.08 | 68.6 | 48.30 | 60.7 | 50.63 | 62.2 | Limit | Limit |
| Qwen3.8-Flash-Next FP8 | 4 | 1,028K BF16 KV, 4 slots, MTP3 | 262,144 | 12.372 | 28.91 | 119.2 | 31.19 | 102.2 | 31.60 | 93.8 | 32.95 | 94.4 | 35.26 | 88.2 | Limit | Limit |
| Qwen3.8-Flash-Next AutoRound int4/int8 | 1 | 256K BF16 KV, 4 slots, MTP3 | 262,144 | 17.514 | 54.88 | 55.3 | 58.08 | 51.1 | 58.42 | 50.2 | 59.72 | 52.1 | 61.92 | 48.4 | Limit | Limit |
| Qwen3.8-Flash-Next AutoRound int4/int8 | 1 | 256K BF16 KV, 4 slots, MTP3, prefill optimizations on | 262,144 | 16.867 | 53.78 | 67.7 | 57.50 | 55.4 | 57.23 | 53.7 | 59.18 | 50.7 | 60.63 | 47.8 | Limit | Limit |
| Qwen3.8-Flash-Next NVFP4 (QAD) | 1 | MXFP8 dense, resident n-gram table, 128K BF16 KV, 4 slots | 131,072 | 20.595 | 39.82 | 46.1 | 41.99 | 44.0 | 42.33 | 44.0 | 43.30 | 41.8 | Limit | Limit | Limit | Limit |
| Qwen3.8-Flash-Next FP4-Local | 1 | MXFP8 dense, mapped n-gram table, 1M FP8 KV, 4 slots, MTP3 + lookup | 1,048,576 | 18.386 | 61.49 | 84.6 | 66.81 | 56.1 | 66.41 | 50.5 | 68.22 | 56.6 | 71.18 | 59.7 | 83.87 | 45.4 |
| GLM-5.3 int4/int8 | 4 | 120K BF16 KV, 8 slots | 122,880 | 70.959 | 64.37 | 29.1 | 76.25 | 25.7 | 80.89 | 24.4 | Limit | Limit | Limit | Limit | Limit | Limit |
| GLM-5.3 int4/int8 | 4 | 208K FP8 KV, 8 slots | 212,992 | 75.099 | 64.18 | 29.2 | 76.24 | 25.7 | 81.06 | 24.2 | 90.13 | 21.9 | Limit | Limit | Limit | Limit |
| GLM-5.3 int4/int8 | 4 | 256K FP4 KV, 8 slots | 262,144 | 74.567 | 64.08 | 29.0 | 75.99 | 26.0 | 80.81 | 24.5 | 89.94 | 22.1 | 109.90 | 18.0 | Limit | Limit |
| GLM-5.3 NF4I8 H32 g128 | 4 | 272K FP8 KV, 8 slots | 278,528 | 74.341 | 64.30 | 29.2 | 76.40 | 25.9 | 81.03 | 24.2 | 90.16 | 21.8 | 109.20 | 18.2 | Limit | Limit |
| GLM-5.3 Mixed346 H32 A8 g128 | 4 | 272K FP8 KV, 8 slots | 278,528 | 55.909 | 83.72 | 42.9 | 92.91 | 37.1 | 95.53 | 32.6 | 100.54 | 32.5 | 107.51 | 31.6 | Limit | Limit |
| DeepSeek-V4.1-Flash MXFP4/FP8 | 4 | 128K compressed KV, 6 slots | 131,072 | 19.131 | 51.99 | 61.3 | 53.67 | 55.2 | 53.88 | 51.4 | 56.32 | 50.3 | Limit | Limit | Limit | Limit |
| DeepSeek-V4.1-Flash MXFP4/FP8 | 4 | 1M compressed KV, 6 slots | 1,048,576 | 18.712 | 50.91 | 57.6 | 53.27 | 54.4 | 54.96 | 51.6 | 56.26 | 49.3 | 59.85 | 46.3 | 66.60 | 44.0 |
| DeepSeek-V4.1-Flash-1017 MXFP4/FP8 | 4 | 1M compressed KV, 8 slots | 1,048,576 | 3.218 | 36.72 | 136.2 | 34.05 | 90.2 | 35.01 | 91.0 | 36.23 | 88.0 | 38.61 | 76.8 | 47.65 | 79.9 |
| DeepSeek-V4.1-Flash-1214 MXFP4/FP8 | 4 | 1M compressed KV, 8 slots | 1,048,576 | 4.629 | 32.15 | 130.0 | 35.82 | 103.2 | 37.64 | 105.9 | 38.25 | 93.9 | 40.42 | 84.1 | 45.06 | 71.6 |
| DeepSeek-V4.1-Flash-1214 EXL3 2.8 bpw | 2 | 1M compressed KV, 4 slots | 1,048,576 | 10.875 | 50.52 | 114.7 | 53.28 | 74.8 | 50.84 | 71.7 | 53.01 | 71.8 | 56.55 | 70.5 | 59.26 | 60.6 |
| DeepSeek-V4.1-Flash-1214 EXL3 2.8 bpw | 4 | 1M compressed KV, 16 slots | 1,048,576 | 8.936 | 28.39 | 176.1 | 33.62 | 116.4 | 34.18 | 108.1 | 35.75 | 106.5 | 38.95 | 102.3 | 42.29 | 84.9 |
| DeepSeek-V4.1-Flash-1017 EXL3 3.5bpw | 4 | 1M compressed KV, 16 slots | 1,048,576 | 11.408 | 33.03 | 148.5 | 36.08 | 88.4 | 36.72 | 87.9 | 38.00 | 83.9 | 41.55 | 77.7 | 45.16 | 70.6 |
| DeepSeek-V4-Flash MXFP4/FP8 | 2 | 1M BF16 KV, 4 slots | 1,048,576 | 35.319 | 57.83 | 53.7 | 62.48 | 50.4 | 64.37 | 48.4 | 67.13 | 44.7 | 70.41 | 41.6 | 80.99 | 39.9 |
| DeepSeek-V4-Flash MXFP4/FP8 | 4 | 1M BF16 KV, 6 slots | 1,048,576 | 26.237 | 36.17 | 83.9 | 39.58 | 88.3 | 41.08 | 79.6 | 44.85 | 75.1 | 49.41 | 70.7 | 58.80 | 66.4 |
| MiMo-V2.6-Flash MXFP4/FP8 | 2 | 128K BF16 KV, 4 slots | 131,072 | 24.421 | 41.19 | 44.3 | 44.83 | 44.4 | 47.98 | 41.5 | 54.95 | 36.3 | Limit | Limit | Limit | Limit |
| MiMo-V2.6-Flash MXFP4/FP8 | 2 | 256K FP8 KV, 4 slots | 262,144 | 26.812 | 41.99 | 45.3 | 47.89 | 41.6 | 53.35 | 37.3 | 64.24 | 31.0 | 86.26 | 23.1 | Limit | Limit |
| MiMo-V2.6-Flash MXFP4/FP8 | 4 | 128K BF16 KV, 4 slots | 131,072 | 16.705 | 23.64 | 79.3 | 26.10 | 76.3 | 28.17 | 70.2 | 32.48 | 61.3 | Limit | Limit | Limit | Limit |
| MiMo-V2.6-Flash MXFP4/FP8 | 4 | 1M BF16 KV, 4 slots | 1,048,576 | 16.632 | 23.42 | 78.3 | 25.90 | 76.9 | 28.10 | 70.9 | 32.29 | 61.7 | 41.41 | 48.1 | 58.40 | 34.1 |
| Qwen3.8-27B FP8 | 1 | DFlash2 drafter, FP8 head, native activations, 768K FP8 KV, fp8 prefill attention, 8 slots | 262,144 | 26.855 | 135.99 | 33.5 | 145.35 | 33.1 | 150.46 | 29.7 | 161.84 | 26.3 | 180.98 | 20.7 | Limit | Limit |
| Qwen3.8-27B NVFP4 | 1 | DFlash2 drafter, FP8 head, 1M FP8 KV, fp8 prefill attention, 8 slots | 262,144 | 16.362 | 106.80 | 59.7 | 114.98 | 41.8 | 120.22 | 36.0 | 131.28 | 34.7 | 151.88 | 29.5 | Limit | Limit |
| Qwen3.8-27B FP8 | 2 | DFlash2 drafter, FP8 head, native activations, 2M FP8 KV, fp8 prefill attention, 8 slots | 262,144 | 20.632 | 75.20 | 60.6 | 81.12 | 62.9 | 84.20 | 57.1 | 90.85 | 41.9 | 105.12 | 43.3 | Limit | Limit |
| Qwen3.8-27B NVFP4 | 2 | DFlash2 drafter, FP8 head, 2M FP8 KV, fp8 prefill attention, 8 slots | 262,144 | 12.464 | 61.96 | 102.9 | 66.86 | 65.8 | 70.05 | 63.9 | 77.20 | 59.0 | 90.58 | 50.3 | Limit | Limit |
| Qwen3.8-27B FP8 | 4 | DFlash2 drafter, FP8 head, native activations, 2M FP8 KV, fp8 prefill attention, 8 slots | 262,144 | 17.315 | 45.91 | 113.4 | 49.68 | 100.6 | 50.99 | 76.9 | 54.31 | 82.4 | 60.93 | 68.6 | Limit | Limit |
| Qwen3.8-27B NVFP4 | 4 | DFlash2 drafter, FP8 head, 2M FP8 KV, fp8 prefill attention, 8 slots | 262,144 | 9.658 | 36.26 | 171.5 | 38.04 | 99.5 | 39.96 | 93.9 | 43.40 | 89.0 | 50.22 | 84.4 | Limit | Limit |
| Qwen3.8-27B NVFP4 | 1 | DFlash2, YaRN 512K, 1,104K FP8 KV, 2 slots | 524,288 | 16.394 | 107.29 | 55.3 | 115.58 | 42.4 | 120.77 | 34.1 | 131.48 | 37.3 | 152.31 | 28.4 | 191.13 | 21.5 |
| Qwen3.8-27B NVFP4 | 1 | DFlash2, YaRN 768K, 1M FP8 KV, 2 slots | 786,432 | 16.426 | 107.27 | 56.6 | 115.54 | 41.6 | 120.87 | 39.1 | 131.70 | 36.5 | 152.34 | 27.9 | 191.38 | 23.8 |
| Flint FP8/NVFP4 | 1 | 512K BF16 KV, 8 slots | 262,144 | 11.720 | 17.37 | 57.6 | 21.03 | 47.5 | 25.23 | 39.6 | 34.03 | 29.4 | 51.46 | 19.4 | Limit | Limit |
| Flint FP8/NVFP4 | 2 | 512K BF16 KV, 8 slots | 262,144 | 8.510 | 9.58 | 104.4 | 11.93 | 83.8 | 14.16 | 70.6 | 18.38 | 54.4 | 26.79 | 37.3 | Limit | Limit |
| Flint FP8/NVFP4 | 4 | 512K BF16 KV, 8 slots | 262,144 | 6.308 | 6.48 | 154.4 | 7.87 | 127.1 | 9.06 | 110.3 | 11.17 | 89.5 | 15.40 | 64.9 | Limit | Limit |
| Inkling 2 Mini NVFP4/MXFP8 | 1 | native activations, DFlash2 adaptive 0–7, 384K BF16 KV, 8 slots | 393,216 | 10.062 | 40.79 | 91.9 | 54.32 | 69.0 | 60.61 | 61.0 | 72.09 | 49.8 | 94.10 | 39.9 | Limit | Limit |
| Inkling 2 Mini NVFP4/MXFP8 | 2 | native activations, DFlash2 adaptive 0–7, 768K BF16 KV, 8 slots | 786,432 | 7.863 | 25.91 | 133.5 | 33.56 | 115.1 | 37.44 | 101.7 | 42.61 | 86.7 | 55.98 | 77.4 | 80.82 | 46.4 |
| Inkling 2 Mini NVFP4/MXFP8 | 4 | native activations, DFlash2 adaptive 0–7, 1.5M BF16 KV, 8 slots | 1,048,576 | 7.385 | 17.76 | 246.4 | 21.49 | 164.8 | 23.97 | 154.2 | 28.36 | 134.2 | 34.69 | 111.7 | 48.76 | 79.2 |
| Inkling 2 Mini NVFP4/MXFP8 | 4 | loop guidance 0.3, native activations, DSpark adaptive 0–7, 1.3M BF16 KV, 8 slots | 1,048,576 | 8.226 | 19.87 | 171.0 | 24.39 | 137.6 | 29.68 | 182.8 | 33.96 | 125.2 | 45.12 | 70.5 | 66.65 | 48.4 |
| Ergo EXL3 3.08 bpw v2 | 4 | DSpark adaptive 0–7, 590K FP8 KV, 4 slots | 589,824 | 40.551 | 75.75 | 40.2 | 82.52 | 42.9 | 81.66 | 40.6 | 82.36 | 37.3 | 89.24 | 34.8 | 99.11 | 29.2 |
| Ergo EXL3 3.08 bpw | 4 | DSpark adaptive 0–7, 481K FP8 KV, 4 slots | 481,280 | 43.665 | 72.99 | 37.6 | 86.52 | 47.9 | 80.94 | 39.9 | 81.42 | 36.0 | 91.75 | 36.0 | Limit | Limit |
| Qwen4-35B-A3B FP8 | 1 | FP8 dense and head, mapped n-gram table, 1M FP8 KV, 8 slots, MTP2 | 1,048,576 | 10.235 | 28.15 | 101.8 | 30.33 | 97.8 | 30.64 | 93.5 | 31.48 | 93.1 | 33.27 | 88.1 | 39.36 | 73.6 |
| Qwen4-35B-A3B FP8 | 2 | BF16 dense, resident n-gram table, 1M BF16 KV, 8 slots, MTP3 | 1,048,576 | 7.731 | 22.94 | 158.8 | 25.39 | 154.5 | 25.07 | 139.4 | 26.47 | 146.0 | 28.96 | 131.4 | 36.57 | 105.6 |

<!-- END context -->

Engine prefill seconds at each context bucket, one uncached sample per cell:

<!-- BEGIN context-prefill -->

| Model / weights | Nodes | Options | 0 | 32K | 64K | 128K | 256K | 512K |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Muse Glimmer 1.5 30B NVFP4 | 1 | native activations, DFlash2 fixed 7, 512K BF16 KV, 8 slots | 0.130 | 19.271 | 41.411 | 99.515 | 287.246 | 941.396 |
| Muse Glimmer 1.5 30B NVFP4 | 2 | native activations, DFlash2 fixed 7, 512K BF16 KV, 8 slots | 0.104 | 13.759 | 30.204 | 70.187 | 180.897 | 543.754 |
| Muse Glimmer 1.5 30B NVFP4 | 4 | native activations, DFlash2 adaptive 1–7, 512K BF16 KV, 8 slots | 0.088 | 10.156 | 21.830 | 49.565 | 123.963 | 330.134 |
| GLM-5.4 Xylolabs EXL3 3.0 bpw | 4 | 80K FP8 KV, 8 slots, adaptive DFlash2 ≤7 | 0.445 | 89.286 | 189.853 | Limit | Limit | Limit |
| GLM-5.4 HawkBearPig EXL3 4.00 bpw v2 | 4 | 80K FP8 KV, 8 slots, adaptive DFlash2 ≤7 | 0.619 | 105.537 | 222.523 | Limit | Limit | Limit |
| GLM-5.4 HawkBearPig EXL3 4.00 bpw v2 | 4 | 80K FP8 KV, 8 slots, plain | 0.507 | 105.652 | 222.873 | Limit | Limit | Limit |
| Ling 3.3 Flash NVFP4 | 4 | 1M BF16 KV, 8 slots, DSpark adaptive 0/3/5 | 0.204 | 21.966 | 45.876 | 99.556 | 235.605 | 611.806 |
| Hy4.1-flash BF12 | 4 | 256K BF16 KV, 8 slots, adaptive DFly2.1 ≤3 | 0.179 | 12.898 | 26.590 | 56.467 | 126.824 | Limit |
| NemoChonk Flash Preview MXFP4/BF16 | 4 | standard, 1M FP8 KV, 8 slots, adaptive MTP ≤7 | 0.145 | 10.700 | 21.976 | 45.944 | 98.116 | 217.700 |
| NemoChonk Flash Preview MXFP4/BF16 | 4 | fast (lossy WY + MXFP8), 1M FP8 KV, 8 slots, adaptive MTP ≤7 | 0.147 | 9.748 | 19.160 | 39.346 | 83.830 | 188.405 |
| NemoChonk Nano Preview MXFP4/MXFP8 | 1 | native activations, 1M FP8 KV, 8 slots, MTP 3 | 0.122 | 8.600 | 17.807 | 39.034 | 90.682 | 224.099 |
| NemoChonk Nano Preview MXFP4/MXFP8 | 2 | native activations, 1M FP8 KV, 8 slots, MTP 3 | 0.080 | 6.236 | 12.853 | 27.669 | 63.338 | 148.879 |
| NemoChonk Nano Preview MXFP4/MXFP8 | 4 | native activations, 1M FP8 KV, 8 slots, MTP 3 | 0.055 | 5.050 | 10.345 | 21.881 | 48.085 | 108.205 |
| MiniMax-M3.1-Flash NVFP4/MXFP8 | 4 | native activations, DSpark adaptive 1/3/5/7, 2M NVFP4 KV, 8 slots | 0.405 | 27.461 | 56.879 | 124.481 | 283.052 | 813.238 |
| GLM-5.3-Flash NVFP4/FP8 | 2 | 160K FP8 KV, 4 slots | 0.253 | 29.145 | 62.934 | 143.432 | Limit | Limit |
| GLM-5.3-Flash NVFP4/FP8 | 2 | 256K FP8 KV, 2 slots | 0.389 | 33.915 | 72.716 | 162.731 | 395.664 | Limit |
| GLM-5.3-Flash NVFP4/FP8 | 4 | 768K BF16 KV, 4 slots | 0.150 | 19.483 | 43.194 | 103.662 | 288.667 | 923.950 |
| GLM-5.3-Flash FP8 | 4 | 384K BF16 KV, 4 slots | 0.331 | 24.243 | 52.909 | 123.326 | 317.875 | Limit |
| GLM-5.3-Flash FP8 | 4 | 512K BF16 KV, 4 slots, 2 GiB prefix cache | 0.322 | 24.234 | 53.010 | 123.934 | 317.535 | 928.123 |
| Qwen3.8-Flash-Next NVFP4 | 1 | FP8 dense | 0.340 | 18.241 | 38.461 | 85.217 | 201.651 | Limit |
| Qwen3.8-Flash-Next NVFP4 | 1 | BF16 dense | 0.285 | 17.776 | 37.215 | 85.029 | 199.488 | Limit |
| Qwen3.8-Flash-Next NVFP4 | 2 | FP8 dense | 0.210 | 30.420 | 64.056 | 138.480 | 314.459 | Limit |
| Qwen3.8-Flash-Next NVFP4 | 2 | FP8 dense, YaRN 512K, 2 slots | 0.210 | 30.052 | 63.962 | 137.367 | 312.204 | 875.869 |
| Qwen3.8-Flash-Next NVFP4 (RadixArk) | 1 | FP8 dense, 256K BF16 KV, 4 slots, MTP2 | 0.345 | 19.703 | 38.793 | 86.157 | 204.820 | Limit |
| Qwen3.8-Flash-Next NVFP4 (RadixArk) | 2 | FP8 dense, 512K BF16 KV, 4 slots, MTP4 | 0.244 | 30.213 | 63.513 | 137.791 | 312.403 | Limit |
| Qwen3.8-Flash-Next FP8 | 2 | 256K BF16 KV, 4 slots, MTP3 | 0.187 | 14.073 | 29.877 | 67.645 | 165.809 | Limit |
| Qwen3.8-Flash-Next FP8 | 4 | 1,028K BF16 KV, 4 slots, MTP3 | 0.149 | 12.372 | 26.452 | 60.661 | 154.108 | Limit |
| Qwen3.8-Flash-Next AutoRound int4/int8 | 1 | 256K BF16 KV, 4 slots, MTP3 | 0.301 | 17.514 | 36.785 | 81.839 | 195.498 | Limit |
| Qwen3.8-Flash-Next AutoRound int4/int8 | 1 | 256K BF16 KV, 4 slots, MTP3, prefill optimizations on | 0.191 | 16.867 | 35.548 | 79.625 | 191.661 | Limit |
| Qwen3.8-Flash-Next NVFP4 (QAD) | 1 | MXFP8 dense, resident n-gram table, 128K BF16 KV, 4 slots | 0.334 | 20.595 | 43.229 | 95.045 | Limit | Limit |
| Qwen3.8-Flash-Next FP4-Local | 1 | MXFP8 dense, mapped n-gram table, 1M FP8 KV, 4 slots, MTP3 + lookup | 0.206 | 18.386 | 38.655 | 83.388 | 196.645 | 510.421 |
| GLM-5.3 int4/int8 | 4 | 120K BF16 KV, 8 slots | 0.821 | 70.959 | 153.616 | Limit | Limit | Limit |
| GLM-5.3 int4/int8 | 4 | 208K FP8 KV, 8 slots | 0.840 | 75.099 | 161.000 | 366.933 | Limit | Limit |
| GLM-5.3 int4/int8 | 4 | 256K FP4 KV, 8 slots | 0.787 | 74.567 | 159.966 | 365.499 | 898.244 | Limit |
| GLM-5.3 NF4I8 H32 g128 | 4 | 272K FP8 KV, 8 slots | 0.945 | 74.341 | 160.953 | 364.771 | 893.299 | Limit |
| GLM-5.3 Mixed346 H32 A8 g128 | 4 | 272K FP8 KV, 8 slots | 0.431 | 55.909 | 124.016 | 292.637 | 753.440 | Limit |
| DeepSeek-V4.1-Flash MXFP4/FP8 | 4 | 128K compressed KV, 6 slots | 0.291 | 19.131 | 43.751 | 126.461 | Limit | Limit |
| DeepSeek-V4.1-Flash MXFP4/FP8 | 4 | 1M compressed KV, 6 slots | 0.294 | 18.712 | 40.931 | 105.382 | 367.554 | 1908.016 |
| DeepSeek-V4.1-Flash-1017 MXFP4/FP8 | 4 | 1M compressed KV, 8 slots | 0.158 | 3.218 | 6.538 | 15.523 | 35.384 | 79.401 |
| DeepSeek-V4.1-Flash-1214 MXFP4/FP8 | 4 | 1M compressed KV, 8 slots | 0.163 | 4.629 | 6.399 | 16.695 | 34.818 | 78.519 |
| DeepSeek-V4.1-Flash-1214 EXL3 2.8 bpw | 2 | 1M compressed KV, 4 slots | 0.210 | 10.875 | 22.023 | 48.224 | 108.679 | 260.299 |
| DeepSeek-V4.1-Flash-1214 EXL3 2.8 bpw | 4 | 1M compressed KV, 16 slots | 0.149 | 8.936 | 18.345 | 39.819 | 89.798 | 221.474 |
| DeepSeek-V4.1-Flash-1017 EXL3 3.5bpw | 4 | 1M compressed KV, 16 slots | 0.163 | 11.408 | 23.198 | 49.323 | 108.606 | 257.946 |
| DeepSeek-V4-Flash MXFP4/FP8 | 2 | 1M BF16 KV, 4 slots | 0.281 | 35.319 | 89.437 | 265.781 | 984.962 | 4679.601 |
| DeepSeek-V4-Flash MXFP4/FP8 | 4 | 1M BF16 KV, 6 slots | 0.190 | 26.237 | 70.847 | 225.675 | 897.362 | 4473.733 |
| MiMo-V2.6-Flash MXFP4/FP8 | 2 | 128K BF16 KV, 4 slots | 0.450 | 24.421 | 63.481 | 182.487 | Limit | Limit |
| MiMo-V2.6-Flash MXFP4/FP8 | 2 | 256K FP8 KV, 4 slots | 0.464 | 26.812 | 72.294 | 218.280 | 725.764 | Limit |
| MiMo-V2.6-Flash MXFP4/FP8 | 4 | 128K BF16 KV, 4 slots | 0.223 | 16.705 | 41.425 | 113.534 | Limit | Limit |
| MiMo-V2.6-Flash MXFP4/FP8 | 4 | 1M BF16 KV, 4 slots | 0.231 | 16.632 | 41.529 | 113.838 | 346.439 | 1160.847 |
| Qwen3.8-27B FP8 | 1 | DFlash2 drafter, FP8 head, native activations, 768K FP8 KV, fp8 prefill attention, 8 slots | 0.226 | 26.855 | 57.385 | 130.619 | 326.161 | Limit |
| Qwen3.8-27B NVFP4 | 1 | DFlash2 drafter, FP8 head, 1M FP8 KV, fp8 prefill attention, 8 slots | 0.145 | 16.362 | 36.845 | 90.206 | 243.917 | Limit |
| Qwen3.8-27B FP8 | 2 | DFlash2 drafter, FP8 head, native activations, 2M FP8 KV, fp8 prefill attention, 8 slots | 0.161 | 20.632 | 43.250 | 94.499 | 221.971 | Limit |
| Qwen3.8-27B NVFP4 | 2 | DFlash2 drafter, FP8 head, 2M FP8 KV, fp8 prefill attention, 8 slots | 0.147 | 12.464 | 26.985 | 62.497 | 157.001 | Limit |
| Qwen3.8-27B FP8 | 4 | DFlash2 drafter, FP8 head, native activations, 2M FP8 KV, fp8 prefill attention, 8 slots | 0.128 | 17.315 | 35.808 | 76.004 | 167.828 | Limit |
| Qwen3.8-27B NVFP4 | 4 | DFlash2 drafter, FP8 head, 2M FP8 KV, fp8 prefill attention, 8 slots | 0.159 | 9.658 | 20.437 | 45.325 | 108.970 | Limit |
| Qwen3.8-27B NVFP4 | 1 | DFlash2, YaRN 512K, 1,104K FP8 KV, 2 slots | 0.147 | 16.394 | 36.871 | 90.248 | 243.612 | 743.854 |
| Qwen3.8-27B NVFP4 | 1 | DFlash2, YaRN 768K, 1M FP8 KV, 2 slots | 0.145 | 16.426 | 36.858 | 90.223 | 243.852 | 744.929 |
| Flint FP8/NVFP4 | 1 | 512K BF16 KV, 8 slots | 0.128 | 11.720 | 36.445 | 133.208 | 503.100 | Limit |
| Flint FP8/NVFP4 | 2 | 512K BF16 KV, 8 slots | 0.088 | 8.510 | 24.437 | 78.201 | 276.200 | Limit |
| Flint FP8/NVFP4 | 4 | 512K BF16 KV, 8 slots | 0.064 | 6.308 | 16.485 | 47.691 | 153.814 | Limit |
| Inkling 2 Mini NVFP4/MXFP8 | 1 | native activations, DFlash2 adaptive 0–7, 384K BF16 KV, 8 slots | 0.117 | 10.062 | 23.408 | 59.604 | 172.991 | Limit |
| Inkling 2 Mini NVFP4/MXFP8 | 2 | native activations, DFlash2 adaptive 0–7, 768K BF16 KV, 8 slots | 0.083 | 7.863 | 17.481 | 41.577 | 109.601 | 345.662 |
| Inkling 2 Mini NVFP4/MXFP8 | 4 | native activations, DFlash2 adaptive 0–7, 1.5M BF16 KV, 8 slots | 0.064 | 7.385 | 15.790 | 35.381 | 85.425 | 233.719 |
| Inkling 2 Mini NVFP4/MXFP8 | 4 | loop guidance 0.3, native activations, DSpark adaptive 0–7, 1.3M BF16 KV, 8 slots | 0.075 | 8.226 | 17.554 | 39.329 | 95.324 | 269.648 |
| Ergo EXL3 3.08 bpw v2 | 4 | DSpark adaptive 0–7, 590K FP8 KV, 4 slots | 0.394 | 40.551 | 85.278 | 184.580 | 425.379 | 1068.094 |
| Ergo EXL3 3.08 bpw | 4 | DSpark adaptive 0–7, 481K FP8 KV, 4 slots | 0.435 | 43.665 | 91.989 | 202.219 | 469.057 | Limit |
| Qwen4-35B-A3B FP8 | 1 | FP8 dense and head, mapped n-gram table, 1M FP8 KV, 8 slots, MTP2 | 0.103 | 10.235 | 21.131 | 45.700 | 108.212 | 259.275 |
| Qwen4-35B-A3B FP8 | 2 | BF16 dense, resident n-gram table, 1M BF16 KV, 8 slots, MTP3 | 0.077 | 7.731 | 16.037 | 35.267 | 86.990 | 225.406 |

<!-- END context-prefill -->

### YaRN retrieval

The earlier YaRN check planted numeric codes at 5%, 25%, 50%, 75% and 95% of each document. The response budget was 768 tokens including reasoning. A hit means the expected code appeared after removing non-digit characters from the response. The two-stream check measures completion; admission can queue a request when the shared KV pool is full.

| Target tokens | Actual prompt tokens | Retrieval hits | Repeated prefix cached | Concurrent requests completed |
|---|---|---|---|---|
| 262,144 | 261,388 | 5/5 | 99.997% | 2/2 |
| 524,288 | 522,619 | 5/5 | 99.999% | 2/2 |

The ~4K control retrieved 5/5 codes. Prefix reuse repeats the final probe.

## Selection microbenchmarks

| Setting | Qwen QSA / DeepSeek CSA2 |
|---|---|
| Hardware | Idle GB10; CUDA graphs |
| Iterations | Five warmups, thirty timed iterations per shape |
| QSA validation | Scores and selections compared with a host oracle |
| CSA2 validation | Selections compared with a host sort of production score keys; score arithmetic is not independently checked |
| Cache conditions | Repeated warm inputs; cold samples evict L2 |
| Scope | Kernel timing, separate from end-to-end service throughput |

The timings from that run stayed with its untracked run record; the benches
are `benchmarks/micro/qsa_index_bench.cu`, `qsa_prefill_bench.cu` and
`csa2_select_bench.cu`.

## Historical external workload

This separate llama-benchy check predates the matrix refresh and uses temperature 1.

| Model / deployment | Workload | Repetitions | Decode tok/s | Prefill tok/s | Record |
|---|---|---|---|---|---|
| DeepSeek-V4-Flash, four nodes | `pp2048 / tg128`, checkpoint sampling defaults, thinking on | 3 × 40 runs | 64.3–65.1 | About 1,380 | Historical checkpoint-default run |

## Reproduce

The tables above summarize historical measurements at the listed revisions.
Raw run artifacts are not part of the project documentation. For new results,
record the source revision, executable hashes, checkpoint revisions, deployment
configuration, actual token counts and repeated timings. Compare old and new
executables on the same idle hardware and preserve failed attempts locally.

Build both executables in the primary checkout, preserving existing work when
changing revisions. Reserve the cluster for one deployment at a time. Keep
startup, downloads and warmup outside timed requests; verify no swapping and
matching operation streams across ranks. Follow [operations](operations.md)
for deployment and restore the original service after testing.

```bash
cmake --preset release
cmake --build build-release --target dgpp_serve_app -j 4
python3 scripts/prepare_data.py download
```

The whole row set for one template, in one command (records under the ignored `benchmarks/results/`; `summarize` and `rows` read them back):

```bash
python3 scripts/serve_campaign.py run --config deploy/cluster_qwen3.8-27b_fp8_w1.example.json \
  --out benchmarks/results/$(date -u +%Y%m%d)-qwen27b-fp8-w1
python3 scripts/serve_campaign.py rows benchmarks/results/<dir> --label "Qwen3.8-27B FP8" --nodes 1 --options "..."
```

For Ling 3.3 Flash, isolate generated HumanEval programs before starting.
Use the scheduled DSpark template for every phase and the same template
with scheduling off for the C1 comparison at depth five.

```bash
python3 scripts/serve_campaign.py run \
  --config deploy/cluster_ling-3.3-flash_nvfp4_w4_dspark.example.json \
  --bin build-release/dgpp-serve --port 18124 --probe-tag ling33-dec29 \
  --phases serving,prefill,context,quality,api,transcripts \
  --mode full5=--no-mtp-schedule --out benchmarks/results/ling33-dspark
```

For Hy4.1-flash, isolate the generated HumanEval programs before running
the quality phase. Keep the shipped adaptive draft schedule throughout.

```bash
python3 scripts/serve_campaign.py run \
  --config deploy/cluster_hy4.1-flash_bf16_w4.example.json \
  --phases serving,prefill,context,quality,api,transcripts \
  --probe-tag 'cluster_hy4.1-flash_bf16_w4-2026-12-26T06:02:39' \
  --out benchmarks/results/hy41-flash-w4
```

For Qwen4, isolate generated HumanEval programs before starting the
campaigns. Run the templates in sequence. Each command includes all
phases, the shipped depth and the three other decode modes.

```bash
for nodes in 2 1; do
  other_depth=2
  if [ "$nodes" = 1 ]; then other_depth=3; fi
  python3 scripts/serve_campaign.py run \
    --config "deploy/cluster_qwen4-35b-a3b_fp8_w${nodes}.example.json" \
    --bin build-release/dgpp-serve --port 18124 --probe-tag "perf-dec-q4${nodes}" \
    --mode plain=--no-mtp --mode mtp1="--mtp-depth 1" \
    --mode "mtp${other_depth}=--mtp-depth ${other_depth}" \
    --out "benchmarks/results/qwen4-w${nodes}-$(date -u +%Y%m%d-%H%M%S)"
done
```

For Avifenesh EXL3 2.8 bpw, use the default phases. Isolate the
generated HumanEval programs before running the quality phase. Run
the two templates in sequence on an idle fabric.

```bash
for nodes in 2 4; do
  tag="avifenesh-0411-w${nodes}"
  python3 scripts/serve_campaign.py run \
    --config "deploy/cluster_deepseek-v4.1-flash-1214_exl3-2.8bpw_w${nodes}.example.json" \
    --probe-tag "$tag" --out "benchmarks/results/$tag-$(date -u +%Y%m%d-%H%M%S)"
done
```

To reproduce a Muse Glimmer row set, take the matching tag from the
[short prefill table](#cold-prefill-at-512-tokens). This example uses
four nodes. Substitute the one- or two-node template and its tag for
the other deployments. Run one campaign at a time.

```bash
python3 scripts/serve_campaign.py run \
  --config deploy/cluster_muse-glimmer-1.5-30b_nvfp4_w4.example.json \
  --phases serving,prefill,context,transcripts,plain \
  --probe-tag cluster_muse-glimmer-1.5-30b_nvfp4_w4-2026-12-19T19:43:05 \
  --out benchmarks/results/glimmer-four
```

To reproduce both January 1 NemoChonk Flash campaigns, use one release
binary with the [optional WY kernels](nemochonk_plan.md#building-the-optional-wy-kernels).
Isolate generated HumanEval code before running the quality phase.
Use the same probe tag and a fresh deployment for each template.

```bash
for profile in w4_fast w4; do
  python3 scripts/serve_campaign.py run \
    --config "deploy/cluster_nemochonk-flash-422b-a24b-preview_mxfp4-bf16_${profile}.example.json" \
    --bin build/dgpp-serve --port 18423 --probe-tag nemo-flash-w4-20270101 \
    --out "benchmarks/results/nemochonk-${profile}" || exit 1
done
```

For DeepSeek-V4.1-Flash-1214 MXFP4/FP8, run all phases and the eight extra decode
modes on an idle four-node cluster. The quality phase executes generated
Python for HumanEval. Use an isolated environment.

```bash
out="benchmarks/results/flash-1214-$(date -u +%Y%m%d-%H%M%S)"
python3 scripts/serve_campaign.py run \
  --config deploy/cluster_deepseek-v4.1-flash-1214_mxfp4-fp8_w4.example.json \
  --bin build-release/dgpp-serve --port 18124 --out "$out" \
  --probe-tag flash1214-ds4-dec --mode plain=--no-mtp \
  --mode ds1="--mtp-depth 1 --no-mtp-schedule" \
  --mode ds2="--mtp-depth 2 --no-mtp-schedule" \
  --mode ds3="--mtp-depth 3 --no-mtp-schedule" \
  --mode ds4="--mtp-depth 4 --no-mtp-schedule" \
  --mode ds5="--mtp-depth 5 --no-mtp-schedule" \
  --mode ds6="--mtp-depth 6 --no-mtp-schedule" \
  --mode ds7="--mtp-depth 7 --no-mtp-schedule"
python3 scripts/serve_campaign.py rows "$out" \
  --label "DeepSeek-V4.1-Flash-1214 MXFP4/FP8" --nodes 4 \
  --options "1M compressed KV, 8 slots"
```

For the other December 17–18 templates, use `--phases serving,prefill,context`.
The [short prefill table](#cold-prefill-at-512-tokens) gives each probe tag. Both 1017 runs use the
shipped mode alone. For native MTP, add `--mode plain=--no-mtp` and
`--mode mtpN="--mtp-depth N"` for each fixed-depth control. Skip the
shipped depth when it is already fixed. For GLM, include all three
fixed depths with `--no-mtp-schedule`. For FP4-Local, append
`--no-lookup-draft --lookup-tail 0` to each control.

Qwen 27B and unguided Inkling use the plain and full-seven controls
shown below for Ergo. Only Ergo adds the BF16 KV comparison.
To reproduce the December 18 Ergo v2 run on dedicated inference hosts,
verify [the Linux compaction setting](configuration.md#linux-memory-compaction)
on every rank first. Schedule the run outside host maintenance windows.

```bash
out="benchmarks/results/ergo-v2-$(date -u +%Y%m%d-%H%M%S)"
CUDA_DEVICE_MAX_CONNECTIONS=32 python3 scripts/serve_campaign.py run \
  --config deploy/cluster_ergo_exl3-3.08bpw-v2_w4.example.json \
  --bin build-release/dgpp-serve --port 18124 --out "$out" \
  --phases serving,prefill,context --probe-tag perf-dec-ergo \
  --mode plain=--no-dflash --mode full7=--no-mtp-schedule \
  --mode bf16kv="--kv-dtype bf16 --kv-capacity 372096"
python3 scripts/serve_campaign.py summarize "$out"
```

MiniMax and guided Inkling use the same two control flags.

```bash
python3 scripts/serve_campaign.py run \
  --config deploy/cluster_minimax-m3.1-flash_nvfp4-mxfp8_w4.example.json \
  --bin build-release/dgpp-serve --port 18124 --out benchmarks/results/minimax-adaptive \
  --phases serving,prefill,context --probe-tag perf-dec-mm \
  --mode plain=--no-mtp --mode full7=--no-mtp-schedule
```

For matched comparisons across fresh boots, supply the same
`--probe-tag` to both `serve_campaign.py run` commands. This holds the
cold-prefill and context prompt text fixed across runs. By default the
tag includes the label and start time. Check the prompt hashes and
cached-token counts in both records, including the first repeat at each
context length. A later cache hit can hide a missed snapshot on that first
repeat.

Measure an already running server with the maintained clients:

```bash
python3 scripts/timed_load.py 127.0.0.1 18080 \
  --concurrency 1,2,4,8 --classes all --repeat 3 --max-tokens 256 \
  --json-out /tmp/decode.json
.venv/bin/python scripts/serve_context_matrix.py 127.0.0.1 18080 \
  --model nvidia/Qwen3.8-Flash-Next-NVFP4 --tag unique-run-id \
  --json-out /tmp/context.json
python3 scripts/serve_admission_bench.py --help
```

Use the configured host and port. Add `--think` for the full GLM-5.3 serving
sweep and a fresh context tag for each cold run. Install context-client
dependencies from `requirements-tools.txt`. Keep probability diagnostics
separate from timing and report latency alongside throughput.

Inventory checkpoints and resident caches before testing. Remove downloaded
weights and generated resident images only when they were absent from that
inventory and are no longer in use. Store detailed results in ignored local
storage or external artifacts; update the relevant table with its date,
configuration, comparison and limitations. See [testing](testing.md) for the
correctness checks and [benchmark procedures](benchmarking.md) for microbenchmarks.
