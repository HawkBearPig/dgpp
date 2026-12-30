# Switched RoCE collective experiments, December 2026

Four GB10 systems ran one tensor-parallel rank apiece over the existing Ethernet switch. Both ConnectX-7 functions had RoCEv2 GID index 3. dgpp's production transport submits verbs work requests from its CPU bus thread. CUDA kernels stage, validate and consume the data. Owen's one-shot and NCCL were external comparison arms.

These are engineering diagnostics. Deployment throughput figures follow the full campaign in [the benchmark method](../benchmarks.md). In the diagnostic serving comparisons, every rank ran the same binary with zero swap, every completed boot had matching rank operation streams, and each pair used the same requests. Decode measurements use the engine's decode steps. Cold-prefill measurements use the engine's prefill timer.

## Decisions

1. **Advance token ownership for multi-request Ergo decode.** Keep the original fold for every single-request speculative depth. Also retain a small-row cutoff for plain decode when integrating the prototype. Two rows were slower, and the gains grew with larger batches. Review each C1 workload before enabling the change in a shipped template.
2. **Advance paired bulk segments for long prefill.** The outstanding-credit control, bitwise correctness tests, per-rail counters and matched cold prompts support a real benefit. The fresh-server gain was about 2.5% at each target length on this switch.
3. **Keep payload-tail polling as a separate candidate.** The standalone fold improved, but the five-class C1 serving results varied by prompt class and boot. The guarded ownership path can use tail polling only on its partitioned nodes.
4. **Limit further model-layout work to shapes with a plausible payoff.** The exact DeepSeek projection won at 512 rows. Inkling was close to parity at its shipped chunk size and still paid for replicated downstream state. Keep the existing defaults for DeepSeek mHC, Engram and verbs posting. The GPUNetIO result qualifies a two-node transport.

## Receiver, fabric and producer readiness

The hypothesis was that removing redundant receiver polls or a separate flag write would help after accounting for the producer arriving late. On the existing receiver each block polls. A second implementation delegated polling to one block and published readiness to the other blocks. A third used the last payload chunk's generation as the readiness signal, retaining the generation and integrity check on every consumed chunk. Deliberately sending a later chunk before the leading chunk, with a 20 µs delay on the leading write, passed the four-rank BF16 oracle on changing inputs.

Each graph contained 20 BF16 folds. Each entry below is the median of the slowest rank's per-replay time divided by 20, in microseconds. The skew arm delayed a rotating producer by 12 µs before each fold. dgpp ran 120 measured replays. The unmodified Owen benchmark ran 100 samples per arm, interleaved in three blocks.

| Receiver or posting path | 16 KiB | 16 KiB with skew | 144 KiB | 144 KiB with skew |
| --- | ---: | ---: | ---: | ---: |
| dgpp, current per-block flag polling | 20.08 | 30.87 | 45.25 | 53.45 |
| dgpp, one block polls the separate flag | 20.00 | 30.83 | 44.54 | 52.55 |
| dgpp, one block polls the payload tail | 19.38 | 29.99 | 41.89 | 50.08 |
| dgpp, extended verbs and a thread domain | 20.07 | 30.70 | 45.47 | 53.55 |
| Owen one-shot, switched direct peer access | 12.8 | 23.8 | 32.5 | 42.4 |
| NCCL in Owen's harness | 80.7 | 88.7 | 140.5 | 134.0 |

The external delayed run used the same rotating global-timer delay in a patched copy of Owen’s harness. Its direct reduction also agreed bit for bit with an ascending-rank FP32 sum rounded once to BF16 on 16 changed inputs at each size, including four cancellation-sensitive cases. The 144 KiB NCCL medians illustrate the between-run variation of an independently timed control.

Two independent lane sweeps in reverse order found that, with dgpp's current receiver, the second rail reduced the 144 KiB fold from 62.5–62.6 to 48.7–49.3 µs. At 576 KiB it reduced the fold from 171.6–172.1 to 111.4–111.7 µs. This harness measured repeated standalone folds, which explains the separate set of absolute numbers.

With the Ergo 3.08 bpw model, its real weights and KV, and drafting disabled, a four-request graph took 74.27 and 74.36 ms per step on the bracketing controls. One polling block gave 73.82 ms, and polling the payload tail gave 73.51 ms. With weight prefetch disabled, the control took 76.94 ms and the payload-tail variant took 76.62 ms. At one request with prefetch, the control took 37.29–37.44 ms and payload-tail polling took 37.14 ms. All variants generated the same greedy sequences. The observed benefit depends on what else the GPU can execute during the collective.

A separate trace of the original speculative Ergo deployment contained 52,157 generations per rank. For 51,083 consecutive generations where each rank spent 0–3 ms between the previous completion and the current staging point, the across-rank spread of those local durations was 11.62 µs at the median and 122.52 µs at p95. This estimates producer imbalance without subtracting clocks on different hosts. It also includes variation in when the previous fold finished on each rank. Window-average CPU posting time had a median of 3.5–3.7 µs across ranks. The fraction of posting time hidden by GPU work still has to be measured on the model path.

## Token ownership inside Ergo decode

Each MoE rank computed its route partials. The prototype sent those partials to the token owner, which folded them in canonical rank order, ran the original nonlinear route normalization and combine, and disseminated that token’s final hidden row for the next layer. Edge chunks carried their integrity proof to every owner that needed them. This charges the extra dissemination and preserves the model’s rounding order.

The two controls and the treatment all used the same binary, payload-tail receiver, 16-row capture capacity and 38 generated steps per batch. Steady time excludes the first eight steps. All four ranks produced identical token sequences across arms. Head-node NIC counters summed over both functions fell from 32.78 GB to 20.47 GB transmitted for the complete run, including prefill and setup. Only rank zero had usable before/after transmit counters for the initial pair.

| Live requests | Current route fold, first / last control (ms per step) | Token owner (ms per step) |
| ---: | ---: | ---: |
| 1 | 37.24 / 37.30 | 38.03 |
| 4 | 69.88 / 69.92 | 68.72 |
| 10 | 116.92 / 116.64 | 112.03 |

A second graph matrix checked the sizes between those points. At two requests the token owner took 52.63 ms versus 52.20–52.33 ms for the controls. At three it took 57.85 ms versus 58.24–58.28. At 5, 8 and 16 requests it took 80.64, 93.71 and 136.24 ms, versus approximately 82.47, 97.84 and 145.33 ms. The break-even point in this decode-only graph was about three live rows. Speculative verification has a different mapping from rows to requests.

## Single-request serving gate

A single Ergo request can occupy 1, 3, 6 or 8 verification rows. A row-count switch alone would change its collective. The guarded prototype selects token ownership only when the scheduler guarantees batched graphs are used for at least two live requests **and** the graph itself contains more than one request slot. A singleton family, scalar verification at any depth, and a configuration that permits batched replay for one request all retain the prior route fold. Only the partitioned nodes use payload-tail polling in this arm. The first guarded boot recorded all four single-request depths with ownership off and 35 distinct multi-request slot/row combinations with ownership on.

The validation used the original release, guarded build, same-build control, guarded build again and original release again, each on a fresh server. Each measured six single-request samples for each of chat, code, JSON, math and prose, plus C4 code and prose. A four-request 16/32/64/128-token drain and a subsequent solo request exercised the transition back to C1. Separate cold 512- and 2,048-token targets exercised first-request latency. The release decision uses class-by-class C1 comparisons, since a pooled average can hide a loss in one workload.

Across the two guarded boots, every C1 class was within +0.08% to +1.06% of the mean of the bracketing original-release boots. Release-to-release variation itself reached 2.77% on code and 3.99% on math. At C4, the guarded boots gained 5.93% on code and 3.99% on prose relative to those release means. In the 30-request single-user sample the guarded p95 time to first streamed output was 509–511 ms, versus 508–558 ms on the two releases. Median cold prefill for the short target was 1.206–1.207 s versus 1.203–1.204 s, and for the longer target it was 3.779–3.784 s versus 3.783–3.795 s. Effects below a percent still require a larger non-regression study for release qualification.

Two disabled controls using the **same experimental binary** isolate the change more closely. The table gives relative change in engine decode tokens/s for the mean of the two guarded boots. Every completion under test matched the corresponding release text, including the four-to-one transition. Speculative scheduling could still choose different step counts between boots.

| Prompt class | Guarded vs same binary, C1 | Guarded vs original release, C1 | Guarded vs same binary, C4 |
| --- | ---: | ---: | ---: |
| Chat | +0.09% | +0.49% | — |
| Code | +0.06% | +1.06% | +4.63% |
| JSON | +0.22% | +0.28% | — |
| Math | −0.68% | +0.97% | — |
| Prose | +0.01% | +0.08% | +3.48% |

The C1 math difference concentrated in the fifth of six repetitions. That 26-step run averaged 88.32 and 90.12 ms/step on the guarded boots, 86.51 and 84.47 ms on the disabled controls, and 97.71 and 84.29 ms on the two releases. Keep this workload in the release gate. The selector preserves the single-request algorithm, while timing still varies between deployments.

Forcing payload-tail polling globally produced C1 changes of −0.74% on chat and −1.12% on JSON against the two disabled controls, alongside gains on code, math and prose. Combining global payload-tail polling with guarded ownership gave +0.61% to +1.22% across C1 and +5.43% / +4.54% on C4 code / prose in one boot. That additional global change has less replication than the guarded ownership comparison. The conservative candidate enables tail polling only on partitioned multi-request nodes.

## DeepSeek residual update and Engram projection

The mHC hypothesis was that the reduction kernel could use its just-rounded BF16 result immediately for the four-stream residual update. The test kept the original ordered FP32 operations, evaluated the deferred combination coefficients before the fold, and compared all four residual streams with an independent oracle. All four ranks passed at 1, 4 and 10 rows.

The Engram hypothesis was that projecting the following layer’s token-dependent embedding early would let its five hidden-width KV rows travel with the preceding FFN partial. The gate still needs the freshly updated residual. On the native DeepSeek-V4.1-Flash-1017 checkpoint, 86 of 88 backbone graph variants fell from 93 to 91 collectives. Two shapes exceeded the staging capacity and retained all 93. Forty draft variants kept their 11 collectives. One fresh-server comparison with the four-deep speculative schedule and prompt classes code and prose found decode differences between −0.5% and +0.2% versus control. The 30 completion texts and the decode-step counts agreed across arms. This layout removed real synchronizations while moving the projection and its bytes onto an earlier part of the critical path.

The first mHC serving comparison moved C4 code by +1.24% and prose by +0.57%. A second treatment followed by a second control gave +0.07% and +0.13%. C1 results across those two comparisons ranged from −0.26% to +0.90%. The reverse order substantially weakened the apparent gain. The workload and its generated responses matched in all four boots.

The DeepSeek boots read the checkpoint with disk-image caching disabled on every arm. The first attempted cache-building boot was stopped before inference when its new files consumed head-node disk space. Its partial cache files were removed and no observation from that boot was used.

## Bulk prefill

The hypothesis was that each phase could amortize one cooperative GPU launch across twice as many stripes. The prototype grew a segment from 16 to 32 MiB, preserved 256 KiB stripes, both rails, the pacing rate, and the physical slot pool. Credits return after the receiver consumes the segment, so the larger segment requires room for 16 outstanding stripes per peer and lane. A control raised that limit to 16 while keeping the original segment. A separate distributed numerical test covered short stripes, uneven tails, in-place and out-of-place cases against the canonical BF16 result.

For a 32 MiB buffer, current all-reduce took 2.793 and 2.808 ms on bracketing runs. Raising only the outstanding limit gave 2.757 ms. Combining segments gave 2.627 ms. At 8 MiB all arms were near 0.76 ms. Each sample used the slowest rank's wall time and each run retained 12 samples after four warm-ups.

On the first serving control, two uncached 33K-token Ergo prompts took 63.405 and 63.490 s in prefill. The paired segments took 59.318 and 59.333 s on exactly the same 33,006 and 33,017 tokens. The eight NIC functions' packet-sequence-error increments summed to 6,793 on the first control and 22 on the candidate across the six 2K/8K/32K probes. Adaptive retransmissions dropped from 27 to zero. Physical receive discards stayed at zero in both cases. These counter differences reflect both traffic pacing and the timing of the workload.

A fresh control repeated the candidate’s boot and warm-up sequence, then ran only the six cold probes. All three boots computed identical prompt lengths with zero cached tokens. The median paired-segment saving was **about 2.5% at each length** against this matched control. The initial control had also run the decode workload before prefill and gives a larger estimate. The matched control recorded 3,304 sequence errors and zero adaptive retransmissions across the eight NIC functions. The fresh-boot comparison supports the timing result even with different absolute counter behavior.

| Cold prompt target | Fresh control prefill (s) | Paired segments prefill (s) |
| ---: | ---: | ---: |
| 2K | 4.010 | 3.910 |
| 8K | 14.968 | 14.601 |
| 32K | 60.815 | 59.326 |

## GPU-initiated posting

Owen's four pinned patches were applied to NVIDIA's GPUNetIO source at `586453728bcab2d4c50574924dc6cf43543c9ed4`. They register coherent host allocations and publish GPU-written work queue entries with a system-scope fence. The sample used handler 1, which builds work queue entries on the GPU and rings the NIC doorbell through a CPU proxy. The existing driver and rdma-core installation supported the build.

The two-node switched ping-pong ran on each lane independently, GID 3, 600 iterations at each of ten sizes. The two half-RTT values were 5.26 and 5.41 µs at one byte, and 8.07 and 8.09 µs at 16 KiB. For context, a separate CPU-only verbs write ping-pong over the same two links averaged 2.49–2.61 µs at one byte and 5.70–5.90 µs at 16 KiB. That control starts and finishes on the CPU. A four-rank production fold still requires peer fan-out, rank ordering, generation handling, integrity checks and graph overlap. A GPU MMIO doorbell has a separate hardware qualification requirement. Owen documents a host failure in that mode on Spark. [Patched sample](https://github.com/christopherowen/dgx-spark-networking/tree/b01f350d061a6434c2186df73fa568ab4a9e4aa0/native/gpunetio) · [Owen's mode qualification](https://github.com/christopherowen/dgx-spark-networking/blob/b01f350d061a6434c2186df73fa568ab4a9e4aa0/docs/gpudirect-roadmap.md) · [NVIDIA's GPUNetIO design](https://developer.nvidia.com/blog/doca-gpunetio-gda-ki-unified-gpu-networking/)

The GPU-initiated discrete simulated bifurcation paper measures a persistent receive/solve/reply service and streaming dense couplings. Its end-to-end endpoints differ from the tensor-parallel fold timed here. [Chen, GPU-Initiated Discrete Simulated Bifurcation](https://arxiv.org/abs/2610.06622)

## Token-owned prefill

**Inkling.** The layer-zero comparison used checkpoint embeddings and weights, actual sliding-window paged attention, KV and convolution state carried between chunks, a native routed MoE, its TP fold and its output convolution. The token-sharded arm projected all heads on each token owner, exchanged projected QKV to the head owners, ran attention at the original KV owner, exchanged the head outputs back, projected each of four original shards, summed in canonical order, and gathered the resulting hidden rows for the existing MoE. Both arms used BF16 cuBLAS projections in the pilot. The shipped template also offers packed BF12 weights. The prototype allocates both arms’ BF16 weights in the same process for timing control. A deployed token owner would need an additional 38.47 MiB of BF16 QKV and output-projection weights per rank per local-attention layer.

At a 1,024-row chunk, 32,768 tokens took 136–137 ms through the TP layer and 219 ms through the token-sharded layer with NCCL. **Chunk size changed the conclusion.** At the shipped 4,096-row chunk the same workload took 105.6–106.8 ms with TP, 107.5–108.1 ms with token sharding and NCCL, and 109.5–110.1 ms using Owen’s direct all-to-all and gather. At 8,192 tokens, TP took 28.0–29.3 ms and the NCCL token-owner arm took 26.4–26.5 ms. These are slowest-rank whole-layer times. The layer output, both KV caches and both downstream convolution rings matched bit for bit across all four ranks. Every arm still had to hand back a replicated hidden state. A full-model test would also need global-attention layers, the complete residual stack and an end-to-end serving run.

A second 4,096-row run timed the final gather inside the complete layer. Replicating the hidden state cost roughly 6–7 ms for 32,768 tokens. Four BF16 projection partials issued as one batched GEMM still matched the reference and took 108–109 ms through the layer. Separate GEMMs took 106 ms on the last repeat, with a 273 ms outlier on the first repeat. One full-width GEMM changed 72,088,813 of 75,497,472 downstream output values in that prompt. Keeping the state sharded into a compatible downstream consumer could recover that handoff time. A replacement would also have to pay for the MoE’s routing and weight layout.

**DeepSeek output projection.** The four-rank comparison began at the output of the grouped `wo_a` projection. It used deterministic BF16 activations, real layer-one `wo_b` weights and scale grids, dgpp’s native activation quantization and block-scaled FP8 kernels. The current arm projected its local 2,048 columns and reduced 5,120 BF16 hidden values per token. The token-owner arm exchanged those columns, computed either the original four BF16 partials or one full-width projection, and replicated the resulting hidden row. This charges both ownership transitions. It excludes upstream attention/wo_a, mHC, the MoE and full-model memory pressure.

| Input rows | Current TP, two controls (ms) | Exact token owner, Owen direct (ms) | Exact token owner, NCCL (ms) |
| ---: | ---: | ---: | ---: |
| 128 | 0.343 / 0.352 | 0.416 | 0.914 |
| 512 | 0.798 / 0.794 | 0.708 | 1.280 |
| 2,048 | 2.599 / 2.649 | 2.571 | 2.796 |
| 8,192 | 10.342 / 10.046 | 10.481 | 11.385 |

The exact arm reproduced the TP output. A single full-width GEMM took 8.962 ms at 8,192 rows with direct exchange but changed 16,855,208 of 41,943,040 BF16 values. Its speed cannot be attributed to an equivalent optimization. Replicating the checkpoint’s 5,120 × 8,192 FP8 matrix and scale grid costs another 30.03 MiB per layer per rank in checkpoint storage, about 1.17 GiB across 40 backbone layers. The native loader’s expanded FP32 weight-scale grid and temporary buffers add to that figure. The narrow exact win at 512 rows merits a real-layer test only where the actual scheduler regularly emits that shape and the memory budget permits replication.

## Restoration

All 18 diagnostic serving boots passed the per-rank binary, zero-swap and operation-stream checks. Cold probes reported zero cached tokens. The original four-rank Ergo release was restored on port 18080. Each running executable matched the pre-experiment SHA-256, every rank reported zero swap, the health endpoint returned HTTP 200, and a greedy smoke request returned the requested word. The primary development checkout’s experimental source changes were archived as patches and reversed, and its normal development targets were rebuilt. These results qualify candidates for integration. The full deployment campaign remains the release benchmark.

## References and provenance

The dgpp base was `f7bc05a7b09fd975cc68968eb97dfd6dec8b17f9`. The original serving binary SHA-256 was `3dcdc41ecbad80b7c33954524c231673672d73c394541f1c803ceeaa21ab6e0f`. The DeepSeek diagnostic binary was `0d6b4a37c91704f091df56a7c26e9a0f548aa0b0a642c6661d0fa2daa0ad688d`. The Ergo serving comparison used `48c932f11d7039761e381397e31c3297c68362abd4553f2dfb4c0c4f65945179`. The experiment patch for that build had SHA-256 `33835bf15421a3da710f4bc76f08ab914dda0851209c37f12691b7305a303897`. Matched arms shared the existing working-tree text-template edits.

The C1-guarded binary was `bfdfa0ddca0fde9f620c666e123f2a8e7cf1678e523a9df85c52d65ba8ca7de6`, built from the diagnostic patch with SHA-256 `59ef70156be3bf9e167d0510d2c6f669ec9f9c83993352cea3a304d8c8c34950`.

The external one-shot exercised the pinned checkout on this same switch. Its own correctness gates compare the reduction to NCCL within dtype tolerance and the gather exactly. [Owen benchmark source](https://github.com/christopherowen/dgx-spark-networking/blob/b01f350d061a6434c2186df73fa568ab4a9e4aa0/benchmarks/benchmark_oneshot.py)

The model experiments translate VeloFabric's ideas into dgpp's layouts and buffer lifetimes. The VeloFabric engine's published throughput is outside this comparison. [VeloFabric description](https://github.com/sf-stav/veloGB10/blob/78501b91d783e23b3732e1e0888266e3e1abb8d9/VELO_FABRIC.md) · [DeepSeek all-to-all, reduce-scatter and all-gather](https://github.com/sf-stav/veloGB10/blob/78501b91d783e23b3732e1e0888266e3e1abb8d9/src/dsv41/tp/rdma.rs#L921) · [Inkling TP kernels](https://github.com/sf-stav/veloGB10/blob/78501b91d783e23b3732e1e0888266e3e1abb8d9/kernels/gpu_inkling2/d0_tp_attn.cuh)
