# DGPP

[![CI](https://github.com/HawkBearPig/dgpp/actions/workflows/ci.yml/badge.svg)](https://github.com/HawkBearPig/dgpp/actions/workflows/ci.yml)
[![GB10 build](https://github.com/HawkBearPig/dgpp/actions/workflows/gb10-build.yml/badge.svg)](https://github.com/HawkBearPig/dgpp/actions/workflows/gb10-build.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/HawkBearPig/dgpp)](https://github.com/HawkBearPig/dgpp/releases/latest)
[![Platform](https://img.shields.io/badge/platform-DGX%20Spark%20GB10-76B900.svg)](#getting-started)
[![Checkpoints](https://img.shields.io/badge/%F0%9F%A4%97%20checkpoints-HawkBearPig-yellow.svg)](https://huggingface.co/HawkBearPig)

DGPP is a C++ and CUDA inference engine for NVIDIA DGX Spark (GB10)
systems. It serves large mixture-of-experts and dense language models
through an OpenAI-compatible HTTP API on one Spark, or on two or four
Sparks joined by tensor parallelism over RoCE. The repository holds the
whole stack: CUDA kernels, RDMA collectives, tokenizer, Jinja
chat-template interpreter, scheduler, prefix cache, HTTP service, the
cluster launcher and the deployment templates.

## Why DGPP

- **Built for the Spark.** The GB10's 128 GB of unified memory, its
  tensor cores and its single 200 Gb RoCE port shape every design
  decision: the memory plan, the kernels, the collectives and the NVMe
  tier are written for this box rather than adapted to it.
- **Scales across Sparks.** Two or four nodes serve one model through
  tensor parallelism over RoCE, with the collectives captured inside the
  decode graph. The ranks behave as one machine: rank 0 journals every
  admission, every peer replays the same schedule and checks a digest of
  its operation stream each tick.
- **Serves checkpoints as published.** FP8, NVFP4, MXFP4, MXFP8, packed
  int4 and int8, GPTQ codebooks, AutoRound and EXL3 trellis weights are
  read by kernels written for each format. There is no conversion step
  and no dequantized copy, and BF16 tensors are kept in a lossless 12-bit
  form that rebuilds the exact bits in registers.
- **Exact.** The default chain computes what the checkpoint specifies. A
  greedy request returns the same tokens run after run, on every rank,
  with speculative decoding on or off. Reduced-precision levers are
  explicit keys, off by default and named in the startup log.
- **Fast where it counts.** Graph decode, speculative decoding with MTP
  layers, DeepSeek and MiniMax DSpark blocks or the DFlash2 drafter, continuous
  batching with latency-adaptive prefill, exact prefix caching with an
  NVMe cold tier, KV pools up to 2M tokens and YaRN ramps to 768K
  positions.
- **Complete and operable.** The OpenAI Chat Completions surface with
  tools, structured output, reasoning, logprobs, images, PDF files and video.
  Metrics as JSON and Prometheus. A setup wizard, a cluster launcher,
  versioned releases, a startup memory plan and fast boot from a resident
  image cache. No Python at serving time.
- **Runtime adapters and research inference.** Load compatible LoRA adapters
  alongside the original weights, or use a separate worker to expose logits,
  activations and token scores to external optimization tools. Both features
  require explicit cluster flags. Current support covers GLM-5.3 DSA on one,
  two or four nodes with the [documented execution limits](docs/runtime-adapters.md).
  Adapter startup checks metadata and factors. Full base-weight hashing requires
  the separate `engine.runtime_adapter_verify_weights` flag (default false).

## Performance

The [DGPP tuning guide](docs/optimizing_performance.md) explains how
output budgets, concurrency, caching and scheduling affect response
times, memory use and the answers users receive.

**C1** and **C8** mean one and eight concurrent client requests. Decode
throughput is the combined rate across requests during the engine's
decode steps, excluding prefill and queueing. Ranges span the medians of
five prompt classes, with three runs per class. Cold prefill is the median
time in seconds for uncached prompts at each approximate length.

The table covers the [deployment templates](deploy/README.md) and the
[FP8 GLM-5.3-Flash setup](#supported-models-and-configurations). A dash
means the [serving benchmarks](docs/benchmarks.md#serving-performance)
report no value for that metric. Some earlier runs retained only C1 decode.

| Model / weights | Nodes | C1 decode tok/s | C8 decode tok/s | Cold prefill s at 2K / 8K / 32K |
|---|---:|---:|---:|---:|
| [Ling 3.3 Flash NVFP4 (DSpark)](docs/model_cards/Ling-3.3-flash.md#speculative-decoding) | 4 | 37.7-88.2 | 113.3-178.9 | 1.565 / 5.674 / 23.386 |
| [GLM-5.4 Xylolabs EXL3 3.0 bpw (DFlash2)](docs/glm54.md#xylolabs-30-bpw) | 4 | 25.0-52.1 | 60.5-66.5 | 5.886 / 22.974 / 94.391 |
| [GLM-5.4 HawkBearPig EXL3 4.00 bpw v2 (DFlash2)](docs/glm54.md) | 4 | 24.8-42.9 | 49.1-54.0 | 7.123 / 27.296 / 111.446 |
| [GLM-5.4 HawkBearPig EXL3 4.00 bpw v2 (plain)](docs/glm54.md) | 4 | 16.7-16.7 | 45.6-48.5 | 7.039 / 27.173 / 111.628 |
| GLM-5.3-Flash NVFP4/FP8 (160K FP8 KV) | 2 | 35.6-45.5 | 65.9-70.2 | 2.019 / 7.463 / 30.661 |
| GLM-5.3-Flash NVFP4/FP8 | 4 | 66.9-78.0 | 120.6-131.1 | 1.336 / 4.901 / 20.547 |
| GLM-5.3-Flash FP8 (384K BF16 KV) | 4 | 46.7-51.5 | - | 1.334 / 5.686 / 24.491 |
| GLM-5.3 int4/int8 (120K BF16 KV) | 4 | 28.3-31.4 | - | 3.493 / 16.219 / 70.249 |
| GLM-5.3 NF4I8 H32 g128 | 4 | 27.1-30.6 | - | 3.872 / 17.915 / 76.522 |
| GLM-5.3 Mixed346 H32 A8 g128 | 4 | 29.2-41.1 | 69.2-77.6 | 3.763 / 14.035 / 59.035 |
| GLM-4.7 NVFP4 | 4 | - | - | - |
| Qwen3.8-Flash-Next FP8 | 2 | 51.9-86.5 | 98.3-165.4 | 1.008 / 3.660 / 14.671 |
| Qwen3.8-Flash-Next FP8 | 4 | 83.2-132.5 | 163.8-283.5 | 0.841 / 3.184 / 12.873 |
| Qwen3.8-Flash-Next NVFP4 (FP8 dense) | 1 | 43.5-51.9 | - | 1.363 / 4.522 / 18.054 |
| Qwen3.8-Flash-Next NVFP4 (FP8 dense) | 2 | 62.3-74.9 | - | 2.130 / 7.873 / 28.829 |
| Qwen3.8-Flash-Next NVFP4 (YaRN 512K) | 2 | 65.0-75.9 | - | 1.830 / 7.145 / 28.795 |
| Qwen3.8-Flash-Next FP4-Local | 1 | 38.3-82.2 | 77.5-154.7 | 1.342 / 4.660 / 18.991 |
| Qwen3.8-Flash-Next NVFP4 (RadixArk) | 1 | 44.2-61.0 | - | 1.358 / 4.602 / 18.234 |
| Qwen3.8-Flash-Next NVFP4 (RadixArk) | 2 | 52.1-96.9 | - | 1.870 / 7.179 / 28.922 |
| Qwen3.8-Flash-Next NVFP4 (RadixArk, YaRN 512K) | 1 | - | - | - |
| Qwen3.8-Flash-Next NVFP4 (QAD) | 1 | 41.1-50.2 | - | 1.412 / 5.236 / 21.477 |
| Qwen3.8-Flash-Next NVFP4 (Swift 1.5) | 2 | 54.2-106.1 | - | 1.408 / 4.653 / 16.700 |
| Qwen3.8-Flash-Next AutoRound int4/int8 (optimized prefill) | 1 | 44.2-71.6 | 89.0-145.9 | 1.203 / 4.339 / 17.468 |
| Qwen4-35B-A3B FP8 | 1 | 76.4-109.9 | 209.4-293.6 | 0.726 / 2.680 / 10.643 |
| Qwen4-35B-A3B FP8 | 2 | 95.2-170.6 | 232.1-403.1 | 0.519 / 1.990 / 8.018 |
| Qwen3.8-27B FP8 | 1 | 20.7-48.1 | 92.6-212.5 | 1.927 / 6.507 / 27.003 |
| Qwen3.8-27B FP8 | 2 | 37.0-86.6 | 151.3-329.8 | 1.505 / 5.138 / 20.883 |
| Qwen3.8-27B FP8 | 4 | 57.7-136.8 | 219.4-405.6 | 1.246 / 4.389 / 17.559 |
| Qwen3.8-27B NVFP4 | 1 | 24.9-59.9 | 128.3-258.4 | 1.182 / 4.066 / 16.909 |
| Qwen3.8-27B NVFP4 | 2 | 43.7-103.1 | 201.0-420.0 | 0.957 / 3.294 / 12.876 |
| Qwen3.8-27B NVFP4 | 4 | 68.3-175.2 | 301.8-572.2 | 0.715 / 2.526 / 9.956 |
| Qwen3.8-27B NVFP4 (YaRN 512K) | 1 | 26.5-61.0 | 46.5-96.1 | 1.188 / 4.073 / 16.964 |
| Qwen3.8-27B NVFP4 (YaRN 768K) | 1 | 26.4-60.9 | 46.0-99.9 | 1.188 / 4.073 / 16.948 |
| Qwen3.5-122B-A10B NVFP4 | 1, 2, 4 | - | - | - |
| DeepSeek-V4.1-Flash MXFP4/FP8 (1M KV) | 4 | 41.8-78.2 | - | 1.472 / 4.946 / 19.545 |
| DeepSeek-V4.1-Flash-1017 MXFP4/FP8 | 4 | 72.2-147.3 | 200.7-331.5 | 0.512 / 1.057 / 3.624 |
| DeepSeek-V4.1-Flash-1017 EXL3 3.5 bpw | 4 | 67.5-142.6 | 195.7-297.5 | 1.040 / 3.344 / 12.902 |
| DeepSeek-V4.1-Flash-1214 MXFP4/FP8 | 4 | 73.7-143.9 | 193.4-330.5 | 0.512 / 1.056 / 3.444 |
| DeepSeek-V4.1-Flash-1214 EXL3 2.8 bpw | 2 | 54.1-98.6 | 95.5-171.9 | 1.075 / 3.352 / 11.746 |
| DeepSeek-V4.1-Flash-1214 EXL3 2.8 bpw | 4 | 84.1-163.3 | 224.7-351.4 | 0.745 / 2.549 / 9.623 |
| DeepSeek-V4-Flash MXFP4/FP8 | 2 | 40.8-73.6 | - | 2.006 / 7.586 / 36.786 |
| DeepSeek-V4-Flash MXFP4/FP8 | 4 | 65.7-128.2 | - | 1.309 / 5.226 / 27.327 |
| MiniMax-M3.1-Flash NVFP4/MXFP8 | 4 | 30.0-51.4 | 94.6-108.0 | 1.991 / 7.052 / 28.247 |
| MiMo-V2.6-Flash MXFP4/FP8 (256K FP8 KV) | 2 | 40.5-47.0 | - | 1.559 / 5.573 / 27.945 |
| MiMo-V2.6-Flash MXFP4/FP8 (128K BF16 KV) | 4 | 74.4-85.1 | - | 1.105 / 3.966 / 17.627 |
| [Hy4.1-flash BF12 (Tencent BF16)](docs/model_cards/Hy4.1-flash.md#measured-performance) | 4 | 53.2-84.6 | 136.9-184.8 | 1.034 / 3.490 / 13.304 |
| [Hy4.1-flash NVFP4 (RadixArk)](docs/model_cards/Hy4.1-flash.md) | 1, 2, 4 | - | - | - |
| Flint FP8/NVFP4 | 1 | 56.2-58.0 | 197.8-204.0 | 0.484 / 1.951 / 12.077 |
| Flint FP8/NVFP4 | 2 | 104.3-105.2 | 342.5-352.5 | 0.413 / 1.570 / 8.661 |
| Flint FP8/NVFP4 | 4 | 154.8-158.9 | 524.8-542.9 | 0.358 / 1.297 / 6.468 |
| [Muse Glimmer 1.5 30B NVFP4](docs/model_cards/Muse-Glimmer-1.5-30B-NVFP4.md#measured-performance) | 1 | 21.4-62.0 | 131.4-296.8 | 0.948 / 4.993 / 19.933 |
| [Muse Glimmer 1.5 30B NVFP4](docs/model_cards/Muse-Glimmer-1.5-30B-NVFP4.md#measured-performance) | 2 | 40.5-109.7 | 203.4-503.9 | 0.712 / 3.427 / 14.333 |
| [Muse Glimmer 1.5 30B NVFP4](docs/model_cards/Muse-Glimmer-1.5-30B-NVFP4.md#measured-performance) | 4 | 71.9-185.9 | 316.3-648.3 | 0.583 / 2.642 / 10.491 |
| Muse Glimmer 1.5 30B NVFP4A16 Hybrid | 1, 2, 4 | - | - | - |
| [NemoChonk Flash Preview MXFP4/BF16 (standard)](docs/model_cards/NemoChonk-Flash-422B-A24B-Preview.md#four-node-performance) | 4 | 41.2-87.3 | 180.0-256.8 | 0.896 / 2.826 / 11.264 |
| [NemoChonk Flash Preview MXFP4/BF16 (fast, lossy prefill)](docs/model_cards/NemoChonk-Flash-422B-A24B-Preview.md#four-node-performance) | 4 | 41.2-87.4 | 180.2-257.5 | 0.898 / 2.819 / 9.379 |
| [NemoChonk Nano Preview MXFP4/MXFP8](docs/model_cards/NemoChonk-Nano-95B-A7B-Preview.md#measurements) | 1 | 39.9-69.7 | 140.9-220.3 | 0.654 / 2.347 / 9.083 |
| [NemoChonk Nano Preview MXFP4/MXFP8](docs/model_cards/NemoChonk-Nano-95B-A7B-Preview.md#measurements) | 2 | 65.4-114.1 | 257.2-394.5 | 0.460 / 1.687 / 6.530 |
| [NemoChonk Nano Preview MXFP4/MXFP8](docs/model_cards/NemoChonk-Nano-95B-A7B-Preview.md#measurements) | 4 | 113.9-189.4 | 445.7-679.3 | 0.363 / 1.367 / 5.274 |
| Inkling 2 Mini NVFP4/MXFP8 | 1 | 57.3-92.0 | 191.0-261.9 | 0.680 / 2.356 / 10.492 |
| Inkling 2 Mini NVFP4/MXFP8 | 2 | 98.1-155.1 | 305.2-428.4 | 0.545 / 1.919 / 8.178 |
| Inkling 2 Mini NVFP4/MXFP8 | 4 | 139.8-257.8 | 466.8-631.2 | 0.509 / 1.847 / 7.629 |
| [Inkling 2 Mini NVFP4/MXFP8 (loop guidance 0.3)](docs/model_cards/Inkling-2-Mini.md#loop-guidance) | 4 | 100.0-172.7 | 352.3-454.2 | 0.563 / 2.060 / 8.480 |
| Ergo EXL3 3.08 bpw v1 | 4 | 32.3-52.9 | 60.4-88.1 | 3.056 / 11.317 / 45.642 |
| Ergo EXL3 3.08 bpw v2 | 4 | 31.7-62.1 | 62.3-97.7 | 2.854 / 10.317 / 42.180 |
| [Ergo EXL3 3.23 bpw](docs/ergo_plan.md#five-ranks-with-four-tensor-parallel-shards) | 5 | - | - | - |
| Ergo EXL3 3.25 bpw | 4 | - | - | - |
| Ergo EXL3 3.79 bpw | 6 | - | - | - |
| Dory1.0-4B NVFP4 | 1 | - | - | - |

[Muse Glimmer NVFP4](docs/model_cards/Muse-Glimmer-1.5-30B-NVFP4.md#measured-performance),
[NemoChonk Flash](docs/model_cards/NemoChonk-Flash-422B-A24B-Preview.md#decode)
and [NemoChonk Nano](docs/model_cards/NemoChonk-Nano-95B-A7B-Preview.md#decode)
used text completion for all five classes. Each Muse Glimmer NVFP4 and
NemoChonk Flash deployment returned 225 visible responses with zero
reasoning tokens. [Workload and timing](docs/benchmarks.md#workload-and-timing)
describes the prompts and how they vary by model.

[Benchmarks](docs/benchmarks.md) lists source revisions, binary hashes
and [deployment settings](docs/benchmarks.md#hardware-and-configuration),
including earlier scheduler defaults and alternative cache sizes. The
[service-level wall rates](docs/benchmarks.md#service-level-wall-throughput)
include prefill and queueing.

This command [reproduces](docs/benchmarks.md#reproduce) the four-node
MiniMax performance measurements.

```bash
python3 scripts/serve_campaign.py run \
  --config deploy/cluster_minimax-m3.1-flash_nvfp4-mxfp8_w4.example.json \
  --bin build-release/dgpp-serve --port 18124 --out benchmarks/results/minimax-adaptive \
  --phases serving,prefill,context --probe-tag perf-dec-mm \
  --mode plain=--no-mtp --mode full7=--no-mtp-schedule
```

## How it works

```mermaid
flowchart LR
    client["OpenAI-compatible client"] -->|HTTP| http
    subgraph rank0["Rank 0"]
        http["HTTP server and<br/>OpenAI service"] --> sched["Scheduler and<br/>admission journal"]
        sched --> step0["Graph decode step"]
        step0 --> mem0[("Resident weights,<br/>KV pool, prefix cache")]
        mem0 --> nvme0[("NVMe cold tier")]
    end
    subgraph peers["Ranks 1 to 3"]
        step1["Graph decode step"] --> mem1[("Resident weights,<br/>KV pool, prefix cache")]
        mem1 --> nvme1[("NVMe cold tier")]
    end
    sched -.->|"journal over TCP"| step1
    step0 <-->|"collectives over RoCE"| step1
```

One `dgpp-serve` process runs per Spark. Rank 0 serves HTTP, prepares
each request off the HTTP loop, and admits it through a journal that
every peer follows. A prompt whose token prefix matches a cached snapshot
attaches to it, in memory or from the NVMe tier, and prefills only its
suffix in chunks sized to the latency targets. Decode is one captured
graph replay per step for all live requests, with the attention, the
expert layers, the RoCE collectives and the speculative verification
inside the graph. Every rank holds its shard of the weights resident in
the checkpoint's own format and boots from a per-rank resident image.
[DESIGN.md](DESIGN.md) has the architecture and its contracts.

## Supported models and configurations

The node counts link to the shipped templates. The FP8 GLM-5.3-Flash
setup uses the changes described below the table. Model names link to their notes.
Context is the request ceiling the template serves, the lesser of the
checkpoint's positions and the KV pool. Draft names the speculative
mechanism and depth the template ships with.

Both Hy4.1-flash checkpoints, Ling 3.3 Flash, MiniMax M3.1 Flash and Muse Glimmer also
accept [inline MP4 and WebM video](docs/vision.md) with the default build.
Check `input_modalities` on `GET /v1/models` for the active deployment.

| Model | Checkpoint | Weights | Nodes | Context | Draft | Images |
|---|---|---|---|---|---|---|
| [Ling 3.3 Flash](docs/model_cards/Ling-3.3-flash.md) | [Xylolabs/Ling-3.3-flash-NVFP4](https://huggingface.co/Xylolabs/Ling-3.3-flash-NVFP4) | NVFP4 routed experts, BF16 projections | [4](deploy/cluster_ling-3.3-flash_nvfp4_w4_dspark.example.json) | 1M shared | [DSpark, adaptive 0/3/5](docs/model_cards/Ling-3.3-flash.md#speculative-decoding) | yes |
| [GLM-5.4](docs/glm54.md#xylolabs-30-bpw) | [Xylolabs/GLM-5.4-EXL3-3.0bpw](https://huggingface.co/Xylolabs/GLM-5.4-EXL3-3.0bpw) | EXL3 3.0 bpw | [4](deploy/cluster_glm-5.4_exl3-3.0bpw_w4.example.json) | 80K shared | Red Hat DFlash2, adaptive 1-7 | |
| [GLM-5.4](docs/glm54.md) | [HawkBearPig/GLM-5.4-EXL3-4.00bpw-v2](https://huggingface.co/HawkBearPig/GLM-5.4-EXL3-4.00bpw-v2) | EXL3 4.00 bpw v2 | [4 with DFlash2](deploy/cluster_glm-5.4_exl3-4.00bpw-v2_w4_dflash2.example.json), [4 plain](deploy/cluster_glm-5.4_exl3-4.00bpw-v2_w4.example.json) | 80K shared | Red Hat DFlash2, adaptive 1-7, or none | |
| [GLM-5.3-Flash](docs/model_cards/GLM-5.3-Flash-NVFP4-FP8.md) | [HawkBearPig/GLM-5.3-Flash-NVFP4-FP8](https://huggingface.co/HawkBearPig/GLM-5.3-Flash-NVFP4-FP8) | NVFP4 experts, FP8 rest | [2](deploy/cluster_glm-5.3-flash_nvfp4-fp8_w2.example.json), [4](deploy/cluster_glm-5.3-flash_nvfp4-fp8_w4.example.json) | 160K on two, 768K on four | MTP 2 up to two live requests, then 1 | yes |
| GLM-5.3-Flash | [unsloth/GLM-5.3-Flash-FP8](https://huggingface.co/unsloth/GLM-5.3-Flash-FP8) | FP8 | 4, see below | 384K | MTP 1 | yes |
| [GLM-5.3](docs/model_cards/GLM-5.3-Int4-Int8Mix-RTN-g64.md) | [HawkBearPig/GLM-5.3-Int4-Int8Mix-RTN-g64](https://huggingface.co/HawkBearPig/GLM-5.3-Int4-Int8Mix-RTN-g64) | int4 experts, int8 attention | [4](deploy/cluster_glm-5.3_int4-int8_w4.example.json) | 120K | MTP 1 | |
| [GLM-5.3](docs/model_cards/GLM-5.3-NF4I8-GPTQ-H32-g128.md) | [HawkBearPig/GLM-5.3-NF4I8-GPTQ-H32-g128](https://huggingface.co/HawkBearPig/GLM-5.3-NF4I8-GPTQ-H32-g128) | NF4 codebook experts, int8 attention | [4](deploy/cluster_glm-5.3_nf4i8_w4.example.json) | 272K | MTP 1 | |
| [GLM-5.3](docs/model_cards/GLM-5.3-Mixed346-GPTQ-H32-A8-g128.md) | [HawkBearPig/GLM-5.3-Mixed346-GPTQ-H32-A8-g128](https://huggingface.co/HawkBearPig/GLM-5.3-Mixed346-GPTQ-H32-A8-g128) | 3/4/6-bit codebook experts, int8 activations | [4](deploy/cluster_glm-5.3_mixed346_w4.example.json) | 272K | MTP 3 for one live request, then 1 | |
| [GLM-4.7](docs/glm47_plan.md) | [nvidia/GLM-4.7-NVFP4](https://huggingface.co/nvidia/GLM-4.7-NVFP4) | NVFP4 | [4](deploy/cluster_glm-4.7_nvfp4_w4.example.json) | 198K | MTP 1 | |
| [Qwen3.8-Flash-Next](docs/qwen38_flash_next_plan.md) | [Qwen/Qwen3.8-Flash-Next-FP8](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8) | FP8 | [2](deploy/cluster_qwen-3.8-flash-next_fp8_w2.example.json), [4](deploy/cluster_qwen-3.8-flash-next_fp8_w4.example.json) | 256K | MTP 3 | yes |
| [Qwen3.8-Flash-Next](docs/qwen38_single_spark.md) | [nvidia/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4) | NVFP4 | [1](deploy/cluster_qwen-3.8-flash-next_nvfp4_w1.example.json), [2](deploy/cluster_qwen-3.8-flash-next_nvfp4_w2.example.json) | 256K, [512K](deploy/cluster_qwen-3.8-flash-next_nvfp4_w2_yarn512k.example.json) on two | MTP 1 | yes |
| [Qwen3.8-Flash-Next](docs/fp4local_plan.md) | [nvidia/Qwen3.8-Flash-Next-FP4-Local](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local) | NVFP4 experts, MXFP8 attention | [1](deploy/cluster_qwen-3.8-flash-next-fp4local_w1.example.json) | 1M | MTP 3 | yes |
| Qwen3.8-Flash-Next | [RadixArk/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4) | NVFP4 | [1](deploy/cluster_qwen-3.8-flash-next_nvfp4-radixark_w1.example.json), [2](deploy/cluster_qwen-3.8-flash-next_nvfp4-radixark_w2.example.json) | 256K, [512K](deploy/cluster_qwen-3.8-flash-next_nvfp4-radixark_w1_yarn512k.example.json) on one | MTP 2 on one, 4 on two | yes |
| [Qwen3.8-Flash-Next](docs/model_cards/Qwen3.8-Flash-Next-NVFP4-QAD.md) | [local-inference-lab/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/local-inference-lab/Qwen3.8-Flash-Next-NVFP4) | NVFP4 experts, MXFP8 dense | [1](deploy/cluster_qwen-3.8-flash-next_nvfp4-qad_w1.example.json) | 128K | MTP 1 | yes |
| [Qwen3.8-Flash-Next Swift 1.5](docs/model_cards/Qwen3.8-Flash-Next-Swift1.5-NVFP4.md) | [kaushikvira/Qwen3.8-Flash-Next-swift15-nvfp4-dgpp](https://huggingface.co/kaushikvira/Qwen3.8-Flash-Next-swift15-nvfp4-dgpp) | NVFP4 | [2](deploy/cluster_qwen-3.8-flash-next_nvfp4-swift15_w2.example.json) | 256K | MTP 4 | yes |
| [Qwen3.8-Flash-Next](docs/qwen38_autoround_int4_plan.md) | [Saren/Qwen3.8-Flash-Next-W4A16-AutoRound-hybrid-MTP_int4RTN](https://huggingface.co/Saren/Qwen3.8-Flash-Next-W4A16-AutoRound-hybrid-MTP_int4RTN) | AutoRound int4 experts, int8 head | [1](deploy/cluster_qwen-3.8-flash-next_autoround-int4_w1.example.json) | 256K | MTP 3 | yes |
| [Qwen4-35B-A3B](docs/model_cards/Qwen4-35B-A3B-FP8.md) | [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | FP8 experts, BF16 rest | [1](deploy/cluster_qwen4-35b-a3b_fp8_w1.example.json), [2](deploy/cluster_qwen4-35b-a3b_fp8_w2.example.json) | 1M | MTP 2 on one, MTP 3 on two | yes |
| [Qwen3.8-27B](docs/model_cards/Qwen3.8-27B-FP8.md) | [Qwen/Qwen3.8-27B-FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) | FP8 | [1](deploy/cluster_qwen3.8-27b_fp8_w1.example.json), [2](deploy/cluster_qwen3.8-27b_fp8_w2.example.json), [4](deploy/cluster_qwen3.8-27b_fp8_w4.example.json) | 256K | DFlash2 | yes |
| [Qwen3.8-27B](docs/model_cards/Qwen3.8-27B-NVFP4.md) | [unsloth/Qwen3.8-27B-NVFP4](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4) | NVFP4 MLPs, FP8 attention | [1](deploy/cluster_qwen3.8-27b_nvfp4_w1.example.json), [2](deploy/cluster_qwen3.8-27b_nvfp4_w2.example.json), [4](deploy/cluster_qwen3.8-27b_nvfp4_w4.example.json) | 256K, [512K](deploy/cluster_qwen3.8-27b_nvfp4_w1_yarn512k.example.json) and [768K](deploy/cluster_qwen3.8-27b_nvfp4_w1_yarn768k.example.json) on one | DFlash2 | yes |
| [Qwen3.5-122B-A10B](docs/model_cards/Qwen3.5-122B-A10B-NVFP4.md) | [nvidia/Qwen3.5-122B-A10B-NVFP4](https://huggingface.co/nvidia/Qwen3.5-122B-A10B-NVFP4) | NVFP4 experts, BF16 rest | [1](deploy/cluster_qwen3.5-122b-a10b_nvfp4_w1.example.json), [2](deploy/cluster_qwen3.5-122b-a10b_nvfp4_w2.example.json), [4](deploy/cluster_qwen3.5-122b-a10b_nvfp4_w4.example.json) | 256K | MTP 2 | |
| [DeepSeek-V4.1-Flash](docs/model_cards/DeepSeek-V4.1-Flash.md) | [deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) | MXFP4 experts, FP8 dense | [4](deploy/cluster_deepseek-v4.1-flash_mxfp4-fp8_w4.example.json) | 1M | DSpark 4 | |
| [DeepSeek-V4.1-Flash-1017](docs/model_cards/DeepSeek-V4.1-Flash-1017.md) | [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) | MXFP4 experts, FP8 dense | [4](deploy/cluster_deepseek-v4.1-flash-1017_mxfp4-fp8_w4.example.json) | 1M | DSpark 0 to 7 | |
| [DeepSeek-V4.1-Flash-1214](docs/model_cards/DeepSeek-V4.1-Flash-1214.md) | [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | MXFP4 experts, FP8 dense | [4](deploy/cluster_deepseek-v4.1-flash-1214_mxfp4-fp8_w4.example.json) | 1M | DSpark 0 to 7 | yes |
| [DeepSeek-V4.1-Flash-1214](docs/model_cards/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw.md) | [Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw](https://huggingface.co/Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw) | EXL3 2.8 bpw | [2](deploy/cluster_deepseek-v4.1-flash-1214_exl3-2.8bpw_w2.example.json), [4](deploy/cluster_deepseek-v4.1-flash-1214_exl3-2.8bpw_w4.example.json) | 1M | DSpark 0 to 7 on two nodes, 0 to 5 on four | yes |
| [DeepSeek-V4.1-Flash-1017](docs/model_cards/DeepSeek-V4.1-Flash-1017-EXL3-3.5bpw.md) | [LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-3.5bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-3.5bpw) | EXL3 3.5 bpw | [4](deploy/cluster_deepseek-v4.1-flash-1017_exl3-3.5bpw_w4.example.json) | 1M | DSpark 0 to 5 | |
| [DeepSeek-V4-Flash](docs/model_cards/DeepSeek-V4-Flash.md) | [deepseek-ai/DeepSeek-V4-Flash-0731](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731) | MXFP4 experts, FP8 dense | [2](deploy/cluster_deepseek-v4-flash_mxfp4-fp8_w2.example.json), [4](deploy/cluster_deepseek-v4-flash_mxfp4-fp8_w4.example.json) | 1M | DSpark 5 | |
| [MiniMax M3.1 Flash](docs/model_cards/MiniMax-M3.1-Flash.md) | [MiniMaxAI/MiniMax-M3.1-Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash) | NVFP4 experts, MXFP8 dense | [4](deploy/cluster_minimax-m3.1-flash_nvfp4-mxfp8_w4.example.json) | 1M | DSpark adaptive 1/3/5/7 | yes |
| [MiMo-V2.6-Flash](docs/model_cards/MiMo-V2.6-Flash.md) | [XiaomiMiMo/MiMo-V2.6-Flash-RL](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL) | MXFP4 experts, FP8 dense | [2](deploy/cluster_mimo-v2.6-flash_mxfp4-fp8_w2.example.json), [4](deploy/cluster_mimo-v2.6-flash_mxfp4-fp8_w4.example.json) | 256K on two, 128K on four | MTP 1 | |
| [Hy4.1-flash](docs/model_cards/Hy4.1-flash.md) | [tencent/Hy4.1-flash](https://huggingface.co/tencent/Hy4.1-flash) | BF16, lossless BF12 residency | [4](deploy/cluster_hy4.1-flash_bf16_w4.example.json) | 256K shared | DFly2.1 0 to 3 | yes |
| [Hy4.1-flash](docs/model_cards/Hy4.1-flash.md) | [RadixArk/Hy4.1-flash-NVFP4](https://huggingface.co/RadixArk/Hy4.1-flash-NVFP4) | NVFP4 experts, BF12 residency | [1](deploy/cluster_hy4.1-flash_nvfp4_w1.example.json), [2](deploy/cluster_hy4.1-flash_nvfp4_w2.example.json), [4](deploy/cluster_hy4.1-flash_nvfp4_w4.example.json) | 304K / 256K / 920K shared | DFly2.1 0 to 3 | yes |
| [Flint](docs/model_cards/Flint-FP8-NVFP4.md) | [HawkBearPig/flint-FP8-NVFP4](https://huggingface.co/HawkBearPig/flint-FP8-NVFP4) | FP8 and NVFP4 experts, BF16 rest | [1](deploy/cluster_flint_fp8-nvfp4_w1.example.json), [2](deploy/cluster_flint_fp8-nvfp4_w2.example.json), [4](deploy/cluster_flint_fp8-nvfp4_w4.example.json) | 256K | none | |
| [Muse Glimmer 1.5 30B](docs/model_cards/Muse-Glimmer-1.5-30B-NVFP4.md) | [meta-models/Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) | NVFP4 text, MXFP8/NVFP4 vision | [1](deploy/cluster_muse-glimmer-1.5-30b_nvfp4_w1.example.json), [2](deploy/cluster_muse-glimmer-1.5-30b_nvfp4_w2.example.json), [4](deploy/cluster_muse-glimmer-1.5-30b_nvfp4_w4.example.json) | 512K shared | NVFP4 DFlash2, two-bit screen | yes |
| [Muse Glimmer 1.5 30B Hybrid](docs/model_cards/Muse-Glimmer-1.5-30B-NVFP4.md#nvfp4a16-hybrid) | [HawkBearPig/Muse-Glimmer-1.5-30B-NVFP4A16-Hybrid](https://huggingface.co/HawkBearPig/Muse-Glimmer-1.5-30B-NVFP4A16-Hybrid) | W4A16 text, lossless BF12 embedding and head, MXFP8/NVFP4 vision | [1](deploy/cluster_muse-glimmer-1.5-30b_nvfp4a16-hybrid_w1.example.json), [2](deploy/cluster_muse-glimmer-1.5-30b_nvfp4a16-hybrid_w2.example.json), [4](deploy/cluster_muse-glimmer-1.5-30b_nvfp4a16-hybrid_w4.example.json) | 512K shared | NVFP4 DFlash2, two-bit screen | yes |
| [NemoChonk Flash Preview](docs/model_cards/NemoChonk-Flash-422B-A24B-Preview.md) | [mistralai/NemoChonk-Flash-422B-A24B-Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) | MXFP4 experts, MXFP8 expert inputs, BF16 trunk | [3](deploy/cluster_nemochonk-flash-422b-a24b-preview_mxfp4-bf16_w3.example.json), [4](deploy/cluster_nemochonk-flash-422b-a24b-preview_mxfp4-bf16_w4.example.json), [4 fast, lossy prefill](deploy/cluster_nemochonk-flash-422b-a24b-preview_mxfp4-bf16_w4_fast.example.json) | 256K on three, 1M on four | Adaptive MTP ≤3 on three nodes, ≤7 on four | yes |
| [NemoChonk Nano Preview](docs/model_cards/NemoChonk-Nano-95B-A7B-Preview.md) | [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | MXFP4 experts, MXFP8 projections, BF16 GDP | [1](deploy/cluster_nemochonk-nano-95b-a7b-preview_mxfp4-mxfp8_w1.example.json), [2](deploy/cluster_nemochonk-nano-95b-a7b-preview_mxfp4-mxfp8_w2.example.json), [4](deploy/cluster_nemochonk-nano-95b-a7b-preview_mxfp4-mxfp8_w4.example.json) | 1M shared | MTP 3 | yes |
| [Inkling 2 Mini](docs/model_cards/Inkling-2-Mini.md) | [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | NVFP4 and MXFP8 experts, BF16 rest | [1](deploy/cluster_inkling-2-mini_nvfp4-mxfp8_w1.example.json), [2](deploy/cluster_inkling-2-mini_nvfp4-mxfp8_w2.example.json), [4](deploy/cluster_inkling-2-mini_nvfp4-mxfp8_w4.example.json), [4 with loop guidance](deploy/cluster_inkling-2-mini_nvfp4-mxfp8_w4_guided.example.json) | 384K on one, 768K on two, 1M on four | DSpark adaptive 0-7 | yes |
| [Ergo](docs/ergo_plan.md) | [HawkBearPig/Ergo-EXL3-3.08bpw](https://huggingface.co/HawkBearPig/Ergo-EXL3-3.08bpw), [HawkBearPig/Ergo-EXL3-3.25bpw](https://huggingface.co/HawkBearPig/Ergo-EXL3-3.25bpw), [Jerrith2/Ergo-EXL3-3.79bpw](https://huggingface.co/Jerrith2/Ergo-EXL3-3.79bpw) | EXL3, 2 to 6 bits a weight | [4](deploy/cluster_ergo_exl3-3.08bpw_w4.example.json) at 3.08 bpw, [4](deploy/cluster_ergo_exl3-3.25bpw_w4.example.json) at 3.25 bpw, [6](deploy/cluster_ergo_exl3-3.79bpw_w6.example.json) at 3.79 bpw | 491K at 3.08 bpw, 159K at 3.25 bpw, 1,048K at 3.79 bpw | DSpark adaptive 0-7 | |
| [Ergo EXL3 v2](docs/model_cards/Ergo-EXL3-3.08bpw-v2.md) | [HawkBearPig/Ergo-EXL3-3.08bpw-v2](https://huggingface.co/HawkBearPig/Ergo-EXL3-3.08bpw-v2) | EXL3, 2 to 4 bits per routed expert projection, BF16 head | [4](deploy/cluster_ergo_exl3-3.08bpw-v2_w4.example.json) | 576K | DSpark adaptive 0-7 | |
| [Ergo with expert parallelism](docs/ergo_plan.md#five-ranks-with-four-tensor-parallel-shards) | [HawkBearPig/Ergo-EXL3-3.23bpw](https://huggingface.co/HawkBearPig/Ergo-EXL3-3.23bpw) | EXL3 3.23 bpw | [5](deploy/cluster_ergo_exl3-3.23bpw_w5_ep.example.json) | 512K shared | DSpark adaptive 0-7 | |
| [Dory1.0-4B](docs/model_cards/Dory1.0-4B-NVFP4.md) | [nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-NVFP4) | NVFP4 W4A16 | [1](deploy/cluster_dory1.0-4b_nvfp4_w1.example.json) | 256K | none | |

Templates are named `cluster_<model>_<quant>_w<nodes>.example.json`. Copy
one without `.example` and the launcher fills the node addresses, SSH user
and ports from the site's `.env`. A `_yarn512k` or `_yarn768k` variant is
the same deployment with a YaRN rope ramp that raises the request ceiling
past the checkpoint's 262K positions, accepted by the
[release check](docs/qwen_yarn_release_check.md). The
[deployment catalogue](deploy/README.md) explains the naming, the shared
scheduler defaults and the launcher flags that select plain decode, other
draft depths, cache formats and slot counts on any template.

To serve the FP8 GLM-5.3-Flash release, copy the four-node hybrid
template, set `model` to `unsloth/GLM-5.3-Flash-FP8` and lower
`engine.kv_capacity` to 393216. For the single-draft FP8 configuration
in the table, set `engine.mtp_depth` to 1 and remove `engine.mtp_schedule`,
`engine.mtp_schedule_max_live` and `engine.mtp_schedule_options`.
The FP8 experts take 31 GiB more per rank,
and the startup memory plan refuses the hybrid's larger context. The
hybrid itself joins the NVFP4 routed experts of
[dabsLabs](https://huggingface.co/dabsLabs/GLM-5.3-Flash-NVFP4) to the
remaining tensors of the Unsloth FP8 release, and
[the composition tool](tools/compose_nvfp4_hybrid.py) rebuilds it from
those sources.

Image inputs use each checkpoint's own vision encoder, loaded when the
family supports it. See [image inputs](docs/vision.md).

## Getting started

### What you need

Each node is a DGX Spark on DGX OS or another Ubuntu 24.04 aarch64
install, with the NVIDIA driver, rdma-core and Python 3.10 or newer.
Rank 0 also builds, which needs CUDA 13, CMake 3.25 or newer and a C++20
compiler. Multi-node deployments need RoCE between the Sparks and
passwordless SSH from rank 0 to every peer. Each node needs access to the
full checkpoint, from tens of gigabytes for the 27B models to several
hundred for the largest. Use a separate Hugging Face cache per node or
share one over NFS. Keep per-rank resident images on local NVMe. With
shared weights, set [`DGPP_NGRAM_CACHE_DIR`](docs/configuration.md#local-n-gram-tables)
in `.env` to keep DeepSeek Engram and Qwen n-gram lookups local as well.
To build on an x86 workstation, use the Docker
[cross-build](docs/cross-compiling.md).

### Choose a first deployment

- **One Spark.** [Qwen3.8-27B NVFP4](deploy/cluster_qwen3.8-27b_nvfp4_w1.example.json)
  is the general-purpose choice: tools, images, the DFlash2 drafter and a
  1M-token KV pool. [Qwen3.8-Flash-Next NVFP4](deploy/cluster_qwen-3.8-flash-next_nvfp4_w1.example.json)
  is the mixture-of-experts alternative, with the
  [single-Spark guide](docs/qwen38_single_spark.md) behind it.
- **Two Sparks.** [GLM-5.3-Flash](deploy/cluster_glm-5.3-flash_nvfp4-fp8_w2.example.json)
  or [Qwen3.8-27B NVFP4](deploy/cluster_qwen3.8-27b_nvfp4_w2.example.json)
  with a 2M-token pool.
- **Four Sparks.** [DeepSeek-V4.1-Flash-1017](deploy/cluster_deepseek-v4.1-flash-1017_mxfp4-fp8_w4.example.json)
  at 1M tokens of context, or [GLM-5.3-Flash](deploy/cluster_glm-5.3-flash_nvfp4-fp8_w4.example.json)
  at 768K with the NVMe tier ready to enable.

### Set up and start

On an internet-connected Spark that will be rank 0:

```bash
git clone https://github.com/HawkBearPig/dgpp.git
cd dgpp
./scripts/setup.sh
```

The wizard offers the templates by node count, saves the site settings,
checks SSH and dependencies on every node, walks through RoCE lane
selection, builds the release server, downloads the checkpoint once on
rank 0 and syncs the peers, then runs the serving preflight. For a shared
Hub cache, pass `--cache-mode shared` to verify each peer's view in place.
For a gated model, pass `--token-file FILE` with the path to a private
Hugging Face token file on rank 0.
Reruns reuse the build and complete caches. Add `--start` to boot the world
once every check passes, and wait for `READY` before sending requests.

**Dedicated inference nodes.** We recommend setting
`vm.compaction_proactiveness=0` on every Spark to reduce intermittent
decode stalls. This is a one-time Linux setting that the wizard leaves
unchanged. See [setup and rollback](docs/configuration.md#linux-memory-compaction).

The API listens on `0.0.0.0:18080` by default and has no authentication
or TLS. Bind to `127.0.0.1` and put a reverse proxy in front for
anything beyond a trusted network. The
[nginx example](deploy/nginx.example.conf) is a starting point.

### Send a request

Reasoning tokens count toward `max_tokens`, so this short example
requests low reasoning effort:

```bash
MODEL=$(curl --fail -s http://127.0.0.1:18080/v1/models | jq -r '.data[0].id')
jq -n --arg model "$MODEL" \
  '{model:$model,max_tokens:160,reasoning_effort:"low",messages:[{role:"user",content:"Name three primary colors."}]}' \
  | curl --fail http://127.0.0.1:18080/v1/chat/completions \
    -H 'Content-Type: application/json' --data-binary @-
```

### Inspect and stop

```bash
python3 scripts/dgpp-cluster status --config /path/to/deployment.json
python3 scripts/dgpp-cluster down --config /path/to/deployment.json
```

For unattended setup, read-only checks, offline cache sync and the manual
walkthrough, see [getting started](docs/getting-started.md).

## Using the API

Any OpenAI-compatible client works. With the official Python SDK:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:18080/v1", api_key="unused")
model = client.models.list().data[0].id

stream = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "Name three primary colors."}],
    max_tokens=160,
    reasoning_effort="low",
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

| Endpoint | What it serves |
|---|---|
| `POST /v1/chat/completions` | Chat with streaming, function and custom tools under constrained decoding, JSON Schema structured output, reasoning effort levels with `reasoning_content`, logprobs, stop strings, `n`, logit bias, images and PDF files |
| `POST /v1/completions` | Legacy completions |
| `GET /v1/models` | The served model with its input modalities, context limits and reasoning effort mapping |
| `GET /health` | Readiness |
| `GET /metrics` | JSON counters: throughput, prefill, graph batches, speculative acceptance and the caches. Also at `/v1/metrics` |
| `GET /metrics/prometheus` | The same counters in Prometheus text format. Each peer can expose its own on `ports.metrics` |

Agent clients such as opencode and Hermes run against it, and assistant
history forwarded through LiteLLM is accepted with its thinking parts.
The [API profile](docs/openai-compatibility.md) has the full contract,
the extensions and the model-dependent limits.

Logprobs cover generated tokens. Prompt scoring is not implemented.
Non-null `prompt_logprobs` requests are rejected explicitly rather than
accepted without scores. See the API profile for the null/omission behavior.

## Accuracy and correctness

The default serving chain computes what the checkpoint specifies, the
same way every time. A greedy request returns the same tokens run after
run and on every rank, with speculative decoding on or off. Performance
work keeps the cache, rank and speculative contracts exact.
Representation changes such as the packed tensor-core prefill or the
12-bit BF16 form carry bitwise regression gates. Changes to accumulation
order are judged with [numerical accuracy checks](docs/numerics.md) and
matched teacher-forced scoring.

Reduced-precision levers exist, such as FP8 activations for the tensor
cores or BF16 expert partial sums, but never silently. Each is an
explicit `engine.*` key, off by default, carried in the config digest so
every rank runs the same setting, and named in the startup log. A
template turns one on only when its measured quality cost on real
prompts sits inside the default chain's run-to-run band, and the
benchmarks list the default and levers-on rows separately.

## Releases

A release is a versioned tarball installed once per node. It carries the
server, the CUDA runtime it was built against, the launcher scripts, the
templates and a checksum manifest. Published builds are on
[GitHub Releases](https://github.com/HawkBearPig/dgpp/releases), each with
its SHA-256 in the notes.

```bash
CONFIG=/path/to/deployment.json
gh release download --pattern 'dgpp-*.tar.zst'   # the latest published build
scripts/release.sh                                 # or build one from this tree
scripts/dgpp-cluster install dgpp-VERSION.tar.zst --config "$CONFIG"
scripts/dgpp-cluster up --release VERSION --config "$CONFIG"
scripts/dgpp-cluster releases --config "$CONFIG"
```

The version is stamped from the tree at build time and travels on the
journal's settings record, so a world of mixed versions refuses to form.
Versions install side by side. Rolling back is stopping the service and
selecting an older one. See [release and install](docs/release-install.md).

## Configuration and operation

Start from the template for your model and node count. Use the
[tuning guide](docs/optimizing_performance.md) to compare tradeoffs and
the [configuration reference](docs/configuration.md) to check supported
values and defaults.
[Operations](docs/operations.md) covers booting, stopping and watching a
world, memory on a node, failure semantics and health checks.
[Tools](docs/tools.md) lists the serving, diagnostic and validation
commands.

## Source layout

| Path | What |
|---|---|
| `src/serve/` | the HTTP server, the OpenAI-compatible service, the admission journal, the image and file frontends, metrics |
| `src/sched/` | the scheduler, the prefix cache index and the NVMe tier's disk cache |
| `src/engine/` | the session and engine interfaces every model implements, the eager and graph engines, speculative decoding, prefill tasks and batches, memory plans, prefix arenas |
| `src/models/` | one directory per family: `ling` (Ling 3.3 Flash), `glm` (GLM-5.3-Flash), `glm_dsa` (GLM-5.3 and GLM-5.4), `glm4` (GLM-4.7), `qwen` (Qwen3.8-Flash-Next, Qwen3.8-27B, Qwen3.5-122B-A10B), `dsv41`, `dsv4`, `mimo`, `flint`, `inkling2`, `ergo` and the `dflash2` drafter, with the KDA and DSA layer libraries they share |
| `src/kernels/` | the CUDA kernels: GEMV and GEMM for each weight format, attention, MoE, norms, speculative selection and the sampler |
| `src/net/` | the RoCE collective bus, TCP coordination and the roster |
| `src/text/` | the tokenizer, the Jinja chat template, the tool and JSON Schema grammars and their parsers |
| `src/sample/` | the sampler's host math |
| `src/loaders/`, `src/core/`, `src/common/` | safetensors and the Hugging Face cache, arenas and tracing, logging and process memory |
| `apps/` | `dgpp-serve` and the per-family load, forward and bind checks |
| `scripts/` | the cluster launcher, setup, release packaging and the serving, benchmark and fabric operations |
| `tools/` | the Python checkpoint and reference tooling the tests use |
| `deploy/` | the deployment templates and their catalogue |
| `tests/` | the unit, host, loopback and GPU suites |

## Documentation

| Page | What |
|---|---|
| [Getting started](docs/getting-started.md) | guided and manual setup, node prerequisites, checkpoint preparation |
| [Cross-compiling](docs/cross-compiling.md) | building Spark binaries on an x86 workstation with Docker |
| [Networking](docs/networking.md) | node addresses, SSH, RoCE lanes and cache paths |
| [Dependencies](docs/dependencies.md) | the vendored and system libraries |
| [Deployment templates](deploy/README.md) | the template catalogue, naming, shared defaults and launcher flags |
| [Configuration](docs/configuration.md) | every site and deployment setting, its default and its effect |
| [Operations](docs/operations.md) | booting, stopping and watching a world, memory on a node, failure semantics, health |
| [Runtime adapters and research inference](docs/runtime-adapters.md) | LoRA bundles, logits and activation access, configuration and compatibility limits |
| [Release and install](docs/release-install.md) | the packaged release on a fresh cluster |
| [Tools](docs/tools.md) | serving, diagnostic and validation commands |
| [OpenAI API compatibility](docs/openai-compatibility.md) | the request and response contract, extensions, limits and live metrics |
| [Image inputs](docs/vision.md) | the vision path per family, preprocessing, caching and memory |
| [Tokenization](docs/tokenization.md) | how prompts are encoded |
| [HTTP output delivery](docs/http-stream-flush.md) | the streaming flush modes |
| [Speculative decoding](docs/mtp.md) | MTP execution and correctness |
| [Continuous batching](docs/continuous-batching.md) | admission, shared prefill and the adaptive policy |
| [Prefix cache](docs/prefix-cache.md) | prefix reuse and memory sizing |
| [NVMe cold tier](docs/nvme-cache.md) | evicted prefix entries on local NVMe: persistence, explicit reuse across upgrades (`nvme_cache.reuse_binding`), pins, bounds and metrics |
| [Tuning DGPP](docs/optimizing_performance.md) | how request and server settings work together and how to compare changes |
| [Numerics](docs/numerics.md) | judging a numerics change |
| [Benchmarks](docs/benchmarks.md) | every measured serving number with its method and reproduction |
| [Benchmark procedures](docs/benchmarking.md) | the platform, kernel and transport probes |
| [YaRN release check](docs/qwen_yarn_release_check.md) | the long-context acceptance run |
| [Model cards](docs/model_cards/) | per-checkpoint serving notes and measurements |
| Model notes | architecture and port records per family: [Ling 3.3 Flash](docs/ling33_flash_plan.md), [GLM-5.3-Flash NVFP4](docs/nvfp4_plan.md), [GLM-5.4 EXL3](docs/glm54.md), [GLM-5.3](docs/glm53_plan.md), [GLM-4.7](docs/glm47_plan.md), [Qwen3.8-Flash-Next](docs/qwen38_flash_next_plan.md), [Qwen3.5-122B-A10B](docs/qwen35_122b_moe_nvfp4_plan.md), [DeepSeek-V4.1-Flash](docs/deepseek_v41_flash_plan.md), [DeepSeek EXL3](docs/deepseek_v41_flash_exl3_plan.md), [MiMo-V2.6-Flash](docs/mimo_v26_flash_plan.md), [Flint](docs/flint_plan.md), [Inkling 2 Mini](docs/inkling2_mini_plan.md), [Ergo](docs/ergo_plan.md) |
| [Testing](docs/testing.md) | the suites and what each proves |
| [Adding a model](docs/adding_a_model.md) | the checklist for a new family |
| [DESIGN.md](DESIGN.md) | the serving architecture and its contracts |
| [PLAN.md](PLAN.md) | implementation status by milestone |
| [CHANGELOG.md](CHANGELOG.md) | the history by milestone |

## Contributing

[CONTRIBUTING.md](CONTRIBUTING.md) describes the build presets, the test
discipline, the evidence a fabric change needs, the code style and where
things go. Changes are developed against real hardware: a Spark runs the
single-node suites and the four-node fabric runs the multi-node checks
and the serving benchmarks. Every push runs the Python host suites and
the documentation checks, and pushes to `master` cross-compile the server
for the GB10. Bug reports, model requests and feature requests have
[issue templates](.github/ISSUE_TEMPLATE), and
[SECURITY.md](SECURITY.md) says how to report a vulnerability privately.

## Credits

The engine serves checkpoints published by Zhipu AI (GLM), the Qwen
team, DeepSeek, Xiaomi MiMo, RecursiveSI (Flint), Thinking Machines
(Inkling 2) and NVIDIA, and quantized exports by Unsloth, dabsLabs, RadixArk, Saren,
local-inference-lab, kaushikvira, LibertAIDAI and HawkBearPig. The
DFlash2 drafter for Qwen3.8-27B is published by z-lab. The EXL3 weight
format comes from exllamav3. Image decoding uses the vendored stb_image
and simplewebp, and regular expressions use PCRE2.

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
Third-party licenses are recorded in `docs/licenses/`.
