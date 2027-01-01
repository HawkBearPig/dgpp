# DGPP Engine Design

This document describes the implemented serving architecture. The
shared runtime supports the Ling, GLM, Qwen, DeepSeek, MiMo, MiniMax, Flint, Hy4.1-flash, Inkling 2, Muse Glimmer, NemoChonk Flash, NemoChonk Nano and Dory architectures listed
in the [supported-model guide](README.md), with resident loading, tensor
parallelism, decode graphs, sampling, prefix caching and speculative decoding.
World size and memory requirements depend on the model
and configuration.

[Ling 3.3 Flash](docs/ling33_flash_plan.md) alternates seven recurrent
KDA layers with one compressed sparse attention layer. The indexer pools
each group of four keys and selects groups for attention over the original
tokens. The ranks split attention heads and each expert’s intermediate
channels. They replicate the image tower and its Bailing projector.

[Hy4.1-flash](docs/hy41_flash_plan.md) maintains four residual streams.
Its indexed and sliding layers share latent KV pages. The pages also hold
the token IDs for Engram and image coordinates for rotary embeddings.
The four ranks split expert intermediate channels, then reduce the small
latent output while evaluating the replicated shared expert. The loader
writes packed BF12 chunks straight to the resident image.

[Muse Glimmer](docs/muse_glimmer_plan.md) shards the dense MLP and the
query heads. At TP4 each pair of ranks replicates one KV head. The
residual branches reduce before their centered post-norm. The assistant
reads the resulting layer outputs and shares the target's paged block
table. Its candidate screen has no role in target scoring.
The [NVFP4A16 Hybrid](docs/muse_glimmer_plan.md#nvfp4a16-hybrid)
retains separate multipliers within the combined attention projection.
It uses BF16 activations and shares the losslessly packed embedding and
vocabulary-sharded output head with the assistant.

[NemoChonk Flash](docs/nemochonk_plan.md) and
[Nano](docs/nemochonk_nano_plan.md) share the three-stream residual
implementation, recurrent GDP state, sparse MQA cache and Tekken frontend.
The checkpoint and world size determine each rank's state strides, tensor
slices and projection formats. Nano selects experts by adding the routing
bias after the sigmoid. Its draft reads a separately normalized shortcut
from the residual before attention.

On Flash TP4, [optional long-prompt precision settings](docs/nemochonk_plan.md#optional-precision-for-long-text-prefill)
let a single text pass use MXFP8 projections and a blocked GDP recurrence.
The WY build compiles the [FlashInfer b12x GDP prepare and recurrence kernels](https://github.com/local-inference-lab/flashinfer/blob/2aedcc95d37a518792762a38cb3b4ab0b090b892/flashinfer/experimental/b12x/sequence/gdp_prefill/_cute_kernels.py).
dgpp supplies the single-sequence tile tables, convolution history and
checkpoint placement. Both settings can affect subsequent generation.

The attention, weight-placement and state examples below describe
GLM-5.3-Flash unless another family is named. Qwen's GDN/QSA/GR/PLE
operators are documented in [its architecture study](docs/qwen38_flash_next_plan.md),
and GLM-4.7's GQA and NVFP4 layout in [its implementation notes](docs/glm47_plan.md).
MiniMax M3.1's per-head sparse block selection, FP32 routing, published
MXFP8/NVFP4 weights, bundled DSpark and temporal vision encoder are described
in [its implementation record](docs/minimax_m31_flash_plan.md). It uses the
same session, prefill, graph, prefix-cache and speculative-decoding contracts.
Shared session and engine interfaces live in `src/engine/`. A common scheduler
owns admission, fair reader budgets and request lifecycle. `PrefillTask`,
`PrefillContinuation`, `PrefillBatch`, `RowRun` and `GraphBatchMapping` share
resumable prefill and mixed execution across eager and graph adapters; layer
executors supply architecture-specific math and state. See
[continuous batching](docs/continuous-batching.md).

Qwen's QSA indexer preserves its FP32 scoring order and deterministic
score/pool tie rule. Rows whose visible pools fit the selection budget emit
all visible tokens directly, including the incomplete tail, without scoring
or sorting keys. Compression and ring updates still run so later rows can
select from the full history. The streaming top-k merge uses a bitonic
network of width `2 * select_k`, so it requires a power-of-two budget.
Selection uses radix for other budgets or more than 2,048 keys. This rule
also applies when a long row's partition candidates fit in one tile.

Prefill scoring launches only enough pool stripes to cover the chunk's final
position, including cached history, and omits the launch when the whole chunk
fits the selection budget. At 128 rows or more, prefill stores a 32-bit
score per pool and reconstructs the full key from the score and pool index.
For chunks of at least 1,024 rows, adjacent queries from the same request
share loads over their common history starting at 8,192 visible pools.
Starting at 65,536 pools, those chunks also use partitioned selection
when the remaining workspace fits the candidates. Each 16,384-pool
partition contributes up to `select_k` keys to the final merge.
Every discarded key already has at least `select_k` better keys in its
partition, so the merge preserves the global top-k.

Decode and verify keep the full workspace grid. Each row decides whether
to score from its device position on every replay.
This shared BF16 QSA path applies to FP8, NVFP4 and AutoRound int4 experts,
including FP8 dense projections. The
launch and selection validation
also records the rejected bounded decode-grid experiment.

QSA scoring storage (`keys_ws_`, one stripe per activation row) is sized by
the effective per-request context — the lesser of the positional ceiling and
the KV pool, rounded up to a compressed-key pool — not by the pool: a pool
past the ceiling seats more requests and adds no visible keys to any one row
(4.5 GiB at 4096 rows over an 850048-token pool with a 256K ceiling). The
bound holds because no decode row is staged past the ceiling: a request's
lifetime reservation is capped there, so the fixed-width verify's trailing
rows past it are padding (`spec_positions` emits -1, as the chain rows
already did), and admission refuses a prompt-plus-budget past the ceiling.

QSA prefills of at least 128 rows use one warp per query and KV-head group
when the head dimension is 256 and each KV head serves at most 16 query heads.
The warp gathers 16 selected tokens at a time and keeps the online softmax
in registers, using BF16 tensor-core products for QK and PV. It writes the
normalized output directly, bypassing the split-partial combine launch.
Decode, shorter prefills and unsupported groups use the existing partial
kernels. `DGPP_QSA_WARP=0` selects those kernels for all rows. The numerical
comparison and dispatch-boundary checks are recorded in the
warp-prefill validation.

Use [PLAN.md](PLAN.md) for implementation status and
[operations](docs/operations.md) for deployment. Dated measurements here
explain design choices; current benchmark tables and reproduction commands
are in [docs/benchmarks.md](docs/benchmarks.md). GLM-5.3-Flash image
execution is described in §11 and [image inputs](docs/vision.md).

## 1. Goals and decision rules

1. Match the checkpoint and reference implementation before optimizing it.
2. Keep the batch-size-one decode path graph-capturable and allocation-free.
3. Use all measured network and memory paths; do not freeze a performance
   target from nominal specifications or average-rank traffic.
4. Make cache and speculative state transactional. A rejected or evicted
   token must not change committed model state.
5. Expose an OpenAI-compatible text API only after end-to-end parity passes.

Performance targets are set from the completed runtime and a reproducible
workload, not from a third-party implementation. Router traces and a
full-model step profile are mandatory inputs at M4–M6; comparisons with other
engines are optional. The weight floor of a single-stream decode step is
~24.5 ms (5.855 GB/rank/token at the ~240 GB/s the L2-prefetched GEMVs
reach — §3, §7.6); the plain step measures 31.3 ms/token and the MTP step
22.45 ms/token effective (2026-09-03). These figures describe the FP8 checkpoint at TP=4.

Kernels may reassociate fp32 reductions to reduce latency when the
resulting error remains at rounding level. Cross-build regression checks
therefore use logit margins and teacher-forced perplexity
(`scripts/fabric_xcript.py`, `scripts/fabric_logprob.py`; §12).
Greedy MTP must still match plain decode exactly (§9).

## 2. Validated platform facts

### 2.1 Compute and memory

Each DGX Spark has one GB10 Grace Blackwell SoC and 128 GB of coherent LPDDR5x
shared by CPU and GPU. Nominal bandwidth is 273 GB/s; the weight-stream proxy
measures about 230 GB/s. `cudaMalloc` and `cudaHostAlloc` consume the same
physical pool, although their mappings and access behavior differ.

The engine uses explicit residency classes and prefetching. Transparent page
migration is not part of the hot-path design.

### 2.2 ConnectX-7 topology and budget

DGX Spark contains one ConnectX-7 NIC with two physical QSFP ports and two
independent PCIe Gen5 x4 connections to the SoC. One cabled QSFP port appears
as two usable Linux/RoCE lanes:

| lane | PCIe function | Ethernet | RoCE | lab subnet |
|---|---|---|---|---|
| 0 | `0000:01:00.0` | `enp1s0f0np0` | `rocep1s0f0` | fabric 0 |
| 1 | `0002:01:00.0` | `enP2p1s0f0np0` | `roceP2p1s0f0` | fabric 1 |

The `f1` functions belong to the second physical QSFP port and are down in the
current cluster. The two active `f0` lanes are not separate failure domains;
they share one physical 200 Gb/s QSFP link, but they remove the per-PCIe-x4
bottleneck when used together.

Measured node-to-node RC results on 2026-08-27:

- lane 0 alone: 107.64 Gb/s.
- lane 1 alone: 107.64 Gb/s.
- concurrent lanes: 97.98 + 98.05 = **196.03 Gb/s**.
- 2-byte send latency: 2.72 µs typical on lane 0 and 2.46 µs typical on lane 1.
- 9000-byte IP frames pass on both lanes.

CollectiveBus therefore stripes bulk traffic across both `f0` lanes and uses
approximately 24.5 GB/s as the measured aggregate planning ceiling. The bus
defines no per-lane failover (§6.1): the lanes share one physical port, so a
single-lane configuration is a deployment choice at about half bandwidth, not
a recovery mechanism.

Host DCB inspection shows priority-flow-control disabled on all priorities and
global Ethernet pause enabled in both directions. Switch PFC/ECN policy is not
visible from the nodes, but the paired tests reached the physical-link ceiling
without a congestion symptom. Switch inspection and counter deltas are
diagnostics if a future four-node run shows drops, retries, throughput collapse,
or latency spikes; they are not a correctness or deployment prerequisite.

RoCEv2 GID selection: each port's GID table sorts a link-local `fe80::` v2
entry ahead of the routable IPv4-mapped one, and switch forwarding of
link-local is pair-dependent — the M5 four-node mesh measured one-way
silent drops on specific directed pairs while the same QP pair ran cleanly
in reverse. The bus therefore prefers the first non-link-local v2 GID
(lane 0 → `c0a8:58xx`, lane 1 → `c0a8:59xx`), and the M0 tools' numbers
were taken on link-local GIDs — valid for those pairs, but the routable
GIDs are the deployment selection.

### 2.3 Direct NIC-to-GPU consumption

Conventional GPUDirect RDMA registration of `cudaMalloc` memory is unsupported
on DGX Spark. That does not require a bounce copy: the NIC can DMA into an
ibverbs-registered `cudaHostAlloc` slab, which the GPU reads directly from the
coherent memory pool.

The project test sends a 64-byte payload followed by a 64-byte sequence
doorbell as ordered RC SEND work requests. A concurrently running GPU kernel
polls the doorbell with a system-scope acquire and hashes the payload before
publishing a system-scope release acknowledgement. Both active lanes passed
10,000/10,000 changing payloads. This driver/firmware-specific hardware
contract is rerun during deployment and after upgrades.

The rerun is `nic_regress` (M5): one command drives the project test over
every directed node pair on both lanes — the mesh mode derives a
deterministic schedule from `--nodes`, every node processes its obligations
in order (senders connect with bounded retries, receivers hold
identity-checked connections that arrive early), and nodes[0] merges both
endpoints' views into one matrix and one exit code broadcast to all ranks.
Probes use the deployment GID selection (the first routable RoCEv2 GID, as
`VerbsDevice` picks) — not the M0 bench default, which measured the
link-local fe80:: GIDs whose directed-pair drops motivated the routable
selection in the first place. The regression must exercise the path the bus
uses. `nic_regress pair`/`serve` probe a single directed pair (targeted
debugging); `nic_regress selftest` runs the full mesh machinery as a
two-thread world on one device in CI.

Two concurrent 98.04 Gb/s incoming RDMA streams reduced an unrelated pinned
GPU read from 251.5 to 218.4 GB/s (13.2%). Capacity estimates that assume
sustained dual-lane ingress provisionally derate simultaneous GPU memory
bandwidth by 15%. This is a stress-case planning value, not a fixed inference
penalty; M5 replaces it with measurements of the actual collective schedule.

GPUDirect RDMA is closed as unavailable on this platform (re-tested
2026-09-02): `cuMemGetHandleForAddressRange(DMA_BUF_FD)` returns
`CUDA_ERROR_INVALID_VALUE` for `cudaMalloc` memory and `ibv_reg_mr` on a
device pointer fails with EFAULT (no peermem) on all four RoCE functions.
The bus's host-pinned staging, read by the GPU with system-scope loads
(§6.3), is the design the GB10 allows, not a fallback.

The memory controller is shared by the GPU, the CPU cores and the NIC, and it
is a single queue: 3 MB of GPU prefetch in flight added ~12 µs to every
access on the box, including the bus handshake and the engine's posts
(§7.6). Anything that adds memory traffic on a serving node is measured
against the step, not in isolation.

## 3. Checkpoint and decode traffic

The checked revision contains 62 safetensors shards, 76,108 tensors, and
328.33 GB (305.78 GiB) of weights. `tools/checkpoint_audit.py` reads the
checkpoint configuration and headers and emits the authoritative breakdown in
`docs/checkpoint_budget.md`.

Each node resolves the checkpoint from its local Hugging Face cache.
`--model unsloth/GLM-5.3-Flash-FP8` uses `loaders/hf_cache`, with cache
root precedence `HF_HUB_CACHE`, `HF_HOME/hub`, then
`~/.cache/huggingface/hub`. A `refs/main` entry selects the snapshot;
ambiguous or missing snapshots are errors. `--checkpoint-dir` also
accepts fixture or staged directories. Each rank loads its own slices
from the node's checkpoint.

The safetensors reader validates header lengths and payload-relative tensor
offsets before constructing mapped views. Dimensions and offsets must be
nonnegative integers; the checked shape product and dtype width must match
the tensor's byte interval. Scalars and empty tensors remain supported.
Validation preserves the raw header hash used by resident-image cache keys.
Resident-image entries are checked for aligned offsets beyond the header/table
and for byte ranges wholly inside the file. Invalid entries are treated as
missing layers and rebuilt from the checkpoint.
Resident-image payload folds are verified before upload by default;
`DGPP_RESIDENT_CACHE_VERIFY=0` opts out of the payload pass. A read failure,
size mismatch or failed fold causes that layer to be rebuilt and recached.
This validation runs during loading and does not change resident inference.

Resident serving loads the rank's weights at startup and keeps them for
the process lifetime. GLM-5.3-Flash-FP8 requires TP=4 on 128 GB Sparks:
the main stack occupies about 81.77 GiB per rank, and MTP adds about
7.3 GiB. TP=1 and TP=2 exceed the node's memory. The hybrid NVFP4
checkpoint has a smaller footprint; use the memory plan for its exact
configuration. Other families have their own residency requirements.

Every serving family allocates FP32 logits for the configured decode and
MTP verification width, with room for at least one prefill tail per request.
Prefill packs those tails into the buffer; hidden states retain their original
layout for MTP and cache handling. Qwen FP8 and packed heads preserve the full
prefill's dispatch and reduction order. BF16 heads may use a different
accumulation order, validated against FP64 and teacher-forced probabilities.
Diagnostic constructors retain full-row storage.

Streaming mode loads one layer at a time and rereads the checkpoint on
each forward pass. It supports diagnostic runs that cannot hold the full
model. Resident mode uses the same layer builders, with each layer's
allocation retained instead of reused.

The resident loader follows three rules:

- Read source tensors with prefetch/copy/discard so checkpoint pages can
  be reclaimed during loading. Release source mappings when all layers
  have been constructed.
- Construct all layers before serving. Prefill does not trigger a lazy
  weight load.
- Cache finished layer bytes in a per-rank resident image. The key
  includes checkpoint headers, configuration, world, rank, head layout
  and format version. A layer is recorded only after its bytes have
  been written and synchronized, so an interrupted write leaves that
  layer unavailable for restoration. A cached digest accompanies the image.

Images restore through O_DIRECT reads. The recorded GLM-FP8 deployment
reached readiness in 15–25 s with a warm image, versus about 4.5 minutes
from checkpoint shards. `DGPP_RESIDENT_CACHE`,
`DGPP_RESIDENT_CACHE_DIR` and `DGPP_RESIDENT_CACHE_VERIFY` control the
cache; see [operations](docs/operations.md).

The optional [local n-gram cache](docs/configuration.md#local-n-gram-tables)
stores each rank's embedding rows and block scales separately from the
layer images. Loaders translate global hash IDs into offsets in these
files. A writer locks one entry, copies the selected checkpoint ranges,
then synchronizes and renames the file. A reader checks the source identity
and the local CRC32C before reuse. DeepSeek and Qwen can map the files
directly. Qwen can also upload the rows to device memory.

Before allocation, the serving application checks a memory plan covering
weights, caches, activations, scratch and engine buffers. The loader also
checks its resident footprint plus 8 GiB of headroom. Memory locking is
optional, and serving requires no GPU clock override.

Main text configuration:

- 45 layers: 34 KDA linear-attention and 11 DSA/MLA layers.
- hidden size 4096; 64 heads; KDA head dimension 128.
- three dense MLP layers, then 42 MoE layers.
- 288 routed experts, top-8 per token, plus one shared expert.
- one MTP layer.
- DSA `index_kpool=4`, `index_topk=2048`, and
  `index_kpool_always_select_tail=true`.
- RoPE dimension is zero for the MLA query/key path in this checkpoint.

The unique base-text weight set touched at batch size one is 22.415 GB/token.
Vision, input-embedding storage, and the inactive MTP layer are excluded.
Replicated DSA indexers, routers, mHC and norms bring aggregate physical
traffic to 23.420 GB per token across TP=4.

At TP=4, each rank reads 5.855 GB per token with intermediate-dimension
expert slicing. This gives a bandwidth floor of 25.46 ms at 230 GB/s or
24.4 ms at 240 GB/s.

Each rank reads top-k × 3 expert slices per MoE layer regardless of the
selected expert IDs, so routing does not change the FFN weight balance.
`tools/route_trace_traffic.py` can evaluate traffic under alternative
placements. Historical whole-expert placement measurements are kept in
the engineering record.

## 4. Quantized-weight contract

All 37,338 E4M3 matrices have an F32 `weight_scale_inv` tensor whose shape
exactly matches 128×128 blocks. The resident representation is the compressed
E4M3 payload plus its block scales.

“Load” means map, validate, shard, and place that compressed representation.
It never means materializing a persistent BF16 copy. Kernels either consume the
block-scaled representation natively or apply the inverse scales within a
fused conversion/GEMM path. M4 parity tests cover block edges, saturation,
NaN/Inf policy, and real checkpoint slices. An optimization that changes the
resident byte count must update the generated checkpoint budget.

NVFP4 routed experts (2026-09-08, `docs/nvfp4_plan.md`): the composed
checkpoint `dgpp/GLM-5.3-Flash-NVFP4-FP8` carries the main-stack routed
experts as the compressed-tensors triple `weight_packed` (U8 [N, K/2], two
e2m1 codes per byte, low nibble = even element), `weight_scale` (e4m3
[N, K/16], one per 16 elements along K) and `weight_global_scale` (F32 [1]),
with every other tensor — shared experts, dense MLPs, attention, the MTP
layer — the FP8 release's bytes under this same contract. The resident
representation is again the checkpoint's bytes untouched (`Fp4Matrix`:
payload, scales, and a pointer into the layer's gathered global scales);
the dequantized value is `e2m1(code) × (float(scale) / global)`, and
`e2m1(code) × float(scale)` is exact in bf16 (2 + 4 significant bits), so
a kernel's only inexact step is the one division by the global scale,
applied to a finished dot. The TP slice contract is 16 columns (one scale
block, eight packed bytes); row slices need no alignment. The format is
selected by `quantization_config.quant_method = "dgpp_mixed"`
(`GlmExpertFormat`); an FP8 checkpoint's table, bytes and paths are
unchanged. The kernels keep the bytes packed: the decode GEMV core
(`fp4_gemv.cuh`) and the prefill's grouped tensor-core kernel
(`moe_grouped_mma_fp4_kernel`) both decode e2m1 x scale in registers —
exact — and divide by the global scale once per finished dot, so the
routed experts' formula is applied with one rounding fewer than the FP8
path's; the decode slot path, the host grouped path and the sliced fold
are bitwise twins as under FP8, and the tile kernel's grouped form is
bitwise its dense form per segment.

Qwen NVFP4 prefills retain BF16 activations by default (W4A16).
`DGPP_MOE_W4A4=1` opts into native block-scaled W4A4 GEMMs when the
routed batch has at least 256 rows and its widths fit the kernels.
The loader stores the layer's maximum gate/up and down input scales in the
resident image. Activations are quantized per 16 values; gate/up and down
outputs are BF16, and routed accumulation is FP32. The host reference and
device-segmented paths consume the same down-row format. Decode retains
W4A16. Memory plans include the lazy activation workspace only when opted
in, separately from constructor scratch. Calibrated input scales select
the quantizer's global scale but do not enable activation quantization.

## 5. Process, memory, and execution layout

There is one process and one CUDA context per node. Rank 0 additionally owns
request admission, scheduling decisions, and cache-eviction epochs. Every
rank executes the same request order and treats a coordinator epoch mismatch
as fatal to the current batch. As built (M6, §11), rank 0's ownership is
realized by the admission journal: rank 0 is the sole HTTP ingress, every
scheduler tick it runs is one journal record the peers apply before
running the identical tick, and every engine op is a bus collective, so a
record can never interleave a peer's in-flight tick. The adaptive prefill
controller uses completed-pass cost on rank 0 and journals each selected token
limit. Workers replay that limit; independent GPU timings cannot alter their
schedule. The [serving policy](docs/operations.md) exposes shared soft latency
targets, growth/recovery tuning and explicit caps.

### 5.1 Block-boundary invariant

Hidden and residual tensors are **replicated at every transformer-block
boundary**. Replicated norms, mHC, routers and indexers therefore receive
the same inputs on every rank.

| operation | input | local work/output | collective |
|---|---|---|---|
| norm + mHC | replicated hidden | replicated | none |
| q/k/v or KDA projections | replicated hidden | column/head shard | none |
| attention output projection | head shard | partial hidden | all-reduce sum |
| MoE router | replicated hidden | identical top-8 IDs/weights | checksum in debug only |
| routed experts | intermediate-dim slice of every expert | partial hidden sum | FFN all-reduce sum |
| shared/dense MLP | column/row TP | partial hidden | same FFN all-reduce |
| block exit | all-reduced hidden | replicated hidden/residual | none |
| lm head | replicated hidden | vocab-sharded logits | sampling-dependent merge |

Thus a normal layer has one hidden-vector all-reduce after attention and one
after FFN/MoE. Prefill may use reduce-scatter/all-gather internally for large
chunks only if it restores the same replicated boundary and passes parity.

With `engine.ergo_token_owned_decode` enabled, four-rank Ergo on two flag
lanes splits a captured MoE decode batch by contiguous token rows. Each owner sums its routes in rank
order, combines them locally and sends the resulting BF16 hidden rows to
every rank. This requires at least three captured rows and a graph reserved
for multiple live requests. Single-request graphs use the replicated route
fold at every speculative depth. The receiver checks the generation and
payload hash of each chunk, including chunks shared by adjacent owners.

KDA heads and recurrent state are head-sharded. DSA MLA latent and indexer
caches are replicated because every rank begins with the same hidden state and
must make the same sparse-token selection; there is no global score gather.

### 5.2 Weight placement

- routed experts: every expert on every rank, sliced on the intermediate
  dimension (gate/up rows, down columns) exactly like the shared expert —
  per-rank expert bytes are top-k x 3 slices whatever the routing, so no
  rank reads more expert weights at an FFN boundary. The per-rank chain
  runs in fp32: unrounded partial down dots, one
  fma per expert ascending, shared last — and rounds to bf16 once for
  the all-reduce.
- attention, shared-expert, and dense matrices: standard column/row TP.
- router, mHC, norms, and DSA indexer: replicated.
- embeddings and lm head: vocabulary-sharded.
- MTP: the same rules as its corresponding main-layer modules.

The shard generator records the owning ranks and scale geometry. Boot checks
hash all replicated tensors and reconcile per-rank byte totals before graph
capture.

**Quantized slice alignment.** GLM's E4M3 block-scaled matrices use a
128×128 scale grid. A view that retains this grid must start on a
128-element boundary along the sliced axis; otherwise its local scale
indices would address the wrong source blocks. Validators reject those
views. Masked tails at world 1 remain supported.

Qwen's expert slices use a finer local grid where needed: 64 elements at
TP=2 and 32 at TP=4 on the sliced axis. Each local scale repeats its
parent block's value, preserving the checkpoint's dequantized weights.
The shared loaders and kernels carry the scale geometry explicitly.

**Sharded loading.** At TP>1, the loader builds layers directly at each
rank's geometry. The independent full-load plus `GlmTpViews::bind` path
provides a bitwise reference for shard-parity tests. World 1 uses the same
builders with unsliced dimensions.

GLM DSA projections use compressed FP8 pairs when their slices align with
the scale grid. The `q_b_proj` and `o_proj` slices can start mid-block
at some worlds; those configurations read and dequantize the full tensor,
then slice its BF16 representation. The loader's bridge selection and
the TP views use the same alignment rule.

**Boot checks:** the loader folds every replicated tensor's raw source
bytes into a per-layer digest (order-independent, so load order cannot
change it) plus the globals; ranks exchange at startup and a mismatch
pinpoints the layer. Per-rank byte totals reconcile arithmetically: the
sharded-class bytes partition across ranks exactly once and the
replicated+bridge bytes re-read per rank, so
`sum_ranks(source_bytes) == world1_total + (world−1)·verbatim` — a
double-owned or missing row breaks the identity. Load boundaries
synchronize exactly the bump's reader streams (the model's stream plus
the loader's dequant stream), never the whole device: a device-wide wait
in a one-process multi-rank world blocks on peers' spinning collective
kernels — the first-collective stall measured under ~15 ms of thread skew.

### 5.3 Control plane: roster, epochs, health (M5)

Membership and coordination run over TCP — never on the CUDA critical path.
The wire protocol and its validated semantics live in `src/net/roster.hpp`
and the M5 results file; the contract in brief:

- The coordinator (rank 0) seals the roster at epoch 1 once every
  configured rank has announced, or fails startup with exact progress.
  Its own rank is an implicit member (it needs no loopback connection to
  itself). Late joins and rejoins are refused in v1: a replacement member
  would need a state-consistency story that does not exist yet.
- Epochs are owned by the coordinator and carried by every roster frame;
  they advance on membership change (eviction). A rank that observes a
  non-monotonic epoch treats the batch as fatal — the same rule as the
  coordinator epoch mismatch above.
- A rank is evicted on process death (connection EOF) or on a heartbeat
  deadline that applies **only after the roster is sealed** — before the
  seal there is no batch to protect and slow announces are normal. The
  evicted rank receives its final roster so it can tell eviction from
  coordinator loss.
- Rejections carry a reason string, not a bare close: cluster-start config
  errors must be legible in the rank's log. `join()` returns the first
  sealed roster frozen at receipt — a later eviction racing the caller's
  wakeup must not rewrite what the rank was sealed with.
- Coordinator loss (ack deadline) is fatal for the batch; there is no
  coordinator failover in v1.

## 6. CollectiveBus protocol

Each peer pair owns RC QPs on both active lanes — one QP per slot pool per
(peer, lane), so every receive queue is type-predictable: latency (8 KiB) and
bulk (256 KiB) traffic can never consume each other's differently-sized
receive buffers. Each (peer, lane) has one pinned, remotely-writable slab
registered as a single MR, holding send slots, completion cells, receive
slots, doorbell and ack cells, credit staging, and a control cell. Bulk
chunks are striped round-robin across the lanes; small messages use the
lower-latency lane. Nodes cabled to each other without a switch cannot
reach every peer through one device, so a world can name the device for a
peer on each lane (`DGPP_ROCE_PEER_DEVICES`), and that peer's queue pairs
are created there instead of on the lane's device. Every rank recognises
such a world in the rendezvous table, where a rank's endpoints carry more
than one GID. The relay requires two disjoint opposite pairs on both
lanes. Each pair must agree on its intermediate rank for each lane.
On a ring of four with both lanes, the cards between two
opposite ranks forward their credits and short latency rows. The host
between them relays their bulk stripes and the rows that put 40 KiB or more
on a lane (`BulkRelay`). The sender's bulk queue pair ends there, and a
thread sends each piece on to the destination when it has arrived whole.
The sender keeps a row on the latency queue if the relay would exceed
the bulk send queue budget. Each queue retires its own writes.

On a 200 Gb/s link, the bus divides 85% of one PCIe function's
100 Gb/s share among the bulk queue pairs. A chain of four Sparks divides
that budget among three peers on an end port. On a ring of four or five,
the busiest cable carries the adjacent pair and two forwarded pairs per
direction. Both layouts give 28.3 Gb/s per queue pair. The middle cable of
a five-node chain and the busiest possible cable of a six-node ring carry
six pairs per direction, giving 14.2 Gb/s. Ring pacing assumes symmetric
shortest paths, including either route for each pair of opposite nodes.

Receive protocol for slot `S`:

1. the receiver posts payload and doorbell receive buffers and grants a
   credit. The credit grant is an unsignaled 64-byte RDMA WRITE of
   `{hash, slot, seq}` into the sender's registered completion cells — no
   CQE, no consumed receive WR; the sender polls the cell as a pinned flag,
   the same visibility contract as the GPU ack. The record carries the
   consumer's result, so the credit doubles as the message's completion
   notification;
2. the sender posts the payload SEND followed by the doorbell SEND on the
   pool's RC QP; only the doorbell needs a send completion;
3. the GPU observes the doorbell with a system-scope acquire, consumes the
   payload, and publishes its acknowledgement with a system-scope release;
4. the CPU polls the CQ for transport errors and recycles the slot only after
   both the GPU acknowledgement and receive completions are known.

Slots are 64-byte aligned, initialized before kernel launch, and never reused
without a new credit. **Ring discipline**: plain SENDs are consumed FIFO by
the peer's receive ring, so a slot is a ring position, not a free buffer —
the sender assigns slots round-robin per (lane, pool) and may not skip a
busy position; the receiver recycles in ring order; credits therefore
return in ring order. Persistent kernels use an **inactivity** watchdog whose
deadline resets after every message; a reserved stop sequence provides orderly
shutdown. The cross-node hash test and CUDA regression test pin this behavior.

Algorithm selection is size-based, and both machines are built (§6.3):

- replicated hidden vectors (the decode step's 90 boundary folds, the
  pick): the one-shot all-to-all all-reduce over the latency pool, folded
  by a per-collective kernel — recorded as graph nodes in the decode step
  (§6.2).
- prefill chunks: the striped reduce-scatter + allgather over the bulk pool
  (`allreduce_bulk`), both lanes. Four-rank Ergo serving on the flag transport
  pairs two segments on the 32-slot, 256 KiB geometry. The resulting 32 MiB
  segment needs 16 credits per peer and lane. Each lane retains its wire pacing.
- control messages: TCP, never on the CUDA critical path (the roster, §5.3,
  and the admission journal, §11).

### 6.1 Threading and concurrency model

The data plane is a single-threaded polling engine. One dedicated thread owns
every data-plane QP, CQ, credit counter, and slot on the node. The runtime
has exactly three thread roles:

| role | owns | blocks on |
|---|---|---|
| forward/engine | CUDA stream(s), graph launches | stream/graph sync |
| bus poller | all RC QPs/CQs, slots, credits, watchdogs | nothing (bounded poll) |
| control plane | roster TCP (§5.3) | socket deadlines |

The interfaces are the already-pinned ones: GPU↔bus through pinned-memory flag
sequences (the flag protocol; payload-then-doorbell ordering), bus↔control
through roster snapshots. Nothing else crosses threads, so the slot and
credit lifecycles carry no locks.

Why this shape, from measurements rather than taste:

- A dedicated bus thread is *mandatory* under graph capture: the forward
  thread is inside `cudaGraphLaunch` while inbound traffic still needs
  receive-WR recycling and the graph's own send payloads need a reactive
  CPU posting SENDs. The only question is the thread count.
- Bus CPU work is proportional to message count, not bytes — the NIC DMAs
  from registered slabs, so the CPU only posts WRs and polls CQs (~1 µs per
  message, size-independent). A decode step is ~90 collectives; full-rate
  prefill striping at the measured 24.5 GB/s aggregate is on the order of
  10⁵ posts/s. One core stays under half busy at the ceiling, on a
  20-core GB10.
- Logical operations span QPs: an all-reduce step touches a different peer
  each hop, a striped chunk touches both lanes. Splitting threads across
  peers or lanes forces cross-thread joins on slot/credit state — the
  failure mode is silent corruption, not a wrong roster.
- The loop never syscalls on the hot path (`ibv_post_send`/`ibv_poll_cq`
  are user-space MMIO). Completion-channel fds would cost an interrupt plus
  a syscall per event against a measured 2.4–2.7 µs one-way budget, and
  epoll-style demux exists for fd counts this system does not have (12 QPs
  at TP=4: 3 peers × 2 lanes × 2 pools). GPU-ready flags are memory, not
  fds, and cannot be epoll'd anyway.

Loop discipline (the anti-jitter contract, since one thread serves latency
and bulk traffic): each iteration is bounded — at most N posts and M
completion drains, in priority order (GPU-ready latency flags first, bulk
stripes after); per-QP watchdog timestamps are checked once per iteration;
the thread spins through a fixed grace period when idle before resting, so
back-to-back decode steps never reach the resting path. Before a decode
graph exists a resting engine sleeps. Once one exists it parks instead: it
stays on its core and waits in `WFET` on a word that every hand-off from
another thread bumps, for at most 50 µs at a time. A hand-off ends that
park at once, and the bound covers what arrives without one. A CPU without
`WFET` keeps polling.

The engine also parks while a generation is in flight on the write
transport. Such a generation waits only for its own kernel: every block's
record must carry the generation in `ready` before the engine posts the
rows, and in `done` before the walk advances. The flight pass that finds
nothing to do hands back the first record still outstanding, and the engine
parks on it at once, for at most 50 µs. The kernel's store ends the park and
the next pass posts or advances. That a GPU store ends a host park is a
property of the GB10, which `flag_protocol_test` measures. The engine parks
this way only when the walk is all it has, with no eager collective, queued
send or registered request in flight and no stop pending. A window arm or
a stream issue that arrives during such a park waits out the bound, and
neither needs the engine before the generation in flight completes.

The wait for `ready` gets one more step. Every rank's kernel waits for every
peer's rows, so a collective takes as long as the slowest engine of the
world needs to notice its kernel's `ready`, and a park notices a store about
a microsecond later than a poll does. On four nodes that was 0.35 % of a
decode step. The kernel stamps its cell's `gt_start` when it starts and
stores `ready` when its row is copied and fenced, 2.5 to 3 µs later at
decode's row lengths. The engine therefore parks on the stamp until the
kernel has started and polls the records from then on, so the wake's cost
falls inside the kernel's copy. A kernel has started when its stamp is later
than the last generation's done stamp. If the records are still outstanding
50 µs after the start, as with a row of megabytes, the engine parks on them.
The `done` store is in no collective's time, and the engine parks through
that wait.

A breaker guards the property the flight park depends on. A park that ran to
its bound although the word it waited on changed during it woke late, which
a store that ends the park does only when it lands in the park's last
instants. The
engine judges 4,096 such parks at a time. When more than one in 32 woke
late it logs a warning and polls during flights for the rest of the bus's
life. An engine that loses its core during its parks trips the breaker too.
`BusStats` and the engine's stop line carry the park counts, the late wakes
among them, and how many generations' `ready` store the engine found only
after a park.

The bus uses one engine thread for latency and bulk traffic. Per-lane
sender threads are not implemented; any change to that ownership model
would need new contention measurements and protocol validation.

The bus maintains separate latency and bulk submission queues. Each
iteration handles GPU-ready latency work first and bounds bulk posts, so
bulk traffic cannot consume the latency slot pool or starve its receive
buffers. Concurrent latency/bulk operation is tested at the transport
level. Interleaving prefill and decode at the scheduler level is separate
work; the bus does not require serialized traffic classes.

Per-lane failover is deliberately not designed: the two lanes share one
physical port, so its failure takes both, and remapping traffic between them
buys nothing. A lane loss is a transport failure surfaced by the watchdogs.
Configuring the bus with a single lane is a deployment choice at about half
bandwidth, not a recovery mechanism.

### 6.2 GPU-side consumption: per-collective stream kernels

The consumer of received payloads is a short-lived CUDA kernel per collective
step, launched on the engine's stream: it polls the doorbells of the slots
that step depends on (system-scope acquire, bounded by a cycle deadline),
performs the reduction into local memory, writes the result, and publishes
the per-slot acknowledgements (system-scope release) before exiting.

Rejected alternatives, for the record:

- **CPU-mediated completion** (NIC → pinned slab → cudaMemcpy → reduce →
  copy back): two full-data copies per message and the CPU on the critical
  path of every collective. On GB10's unified pool the copies are pure waste
  — the zerocopy bench has the GPU streaming the NIC's landing zone
  directly. It remains the documented emergency fallback if a driver or
  firmware upgrade ever breaks unified visibility, which is exactly why the
  NIC→GPU visibility probe reruns per deployment (M5 deliverable 5).
- **One persistent dispatcher kernel per QP** (six for TP=4): multi-peer
  steps would need inter-kernel coordination that CUDA does not offer
  cheaply — a hand-built scheduler of atomics, the silent-corruption bug
  class; each kernel holds an SM indefinitely; and, decisively, a
  never-terminating kernel does not compose with CUDA graph capture, which
  the decode path requires (goal 2). Making a replayed graph safely wait on
  a persistent kernel requires a graph-side node polling memory that kernel
  writes — at which point the per-collective kernel already exists, plus a
  permanent kernel on top.

What the chosen shape buys: stream order is the dependency scheduler (no
hand-written sync between all-reduce steps and the GEMMs that consume them);
the per-kernel cycle deadline is the §6 inactivity watchdog, one per
collective; the decode step is a fixed launch sequence, hence
graph-recordable; and the doorbell/ack sequence is the one flag protocol
already pinned by `flag_protocol_test` and validated end-to-end by the
NIC→GPU visibility probe.

Cost: one kernel launch per collective step — a few µs uncaptured, under 1%
of the ~32 ms decode-step floor at ~90 collectives, and amortized inside a
replayed graph. A persistent doorbell-watcher hybrid remains a measured
optimization option for a future launch-bound path, not a starting bet.

**Graph capture (d3): each decode shape's fixed launch sequence records once
and replays per token.** The collective kernel becomes a graph node like
any other — the engine no longer launches it and instead *reacts*. The
interfaces that make replay-stable what capture bakes:

- *Per-generation cells.* One pinned 64B ctl per recorded collective node
  per graph variant (vs. the eager machine's single one-flight cell). The
  arm step selects a variant, then resets its cells and assigns the window's monotonic
  generations, `gen_seq` published release-last; the replayed kernel
  acquires it at start and derives its staging row `(g−1)%ring` and its
  exit match from it. Monotonicity means a previous replay's stale
  `done_seq` can never match, so replays of one node are distinct without
  re-recording.
- *The engine generation walk.* `window_count` publishes `window_first` and
  `window_variant`; the engine adopts that shape, posts
  each generation's peer pairs when the kernel's `ready_bits` land (lane 0,
  the cursor ring position — deterministic under the era's exclusivity:
  every latency post in the era is a graph generation, in order), and
  advances on `done_seq == gen`. Stream order serializes the recorded
  kernels, so at most one generation is un-done at a time — a single-flight
  state machine, not a queue. Arm waits for the previous window's walk
  (bounded); finish joins the walk and returns the verdict.
- *The era.* Up to 64 graph variants share one bus era, with disjoint cell
  slabs and write-once node metadata. Harness sends close at the first
  `record_begin`. Eager collectives reject while a variant records or a
  replay window is armed, but run between windows (prefill and its first
  pick need this). Graph reservations and eager pickups share one monotonic
  generation counter, keeping ring positions execution-ordered across shape
  switches.
- *Consumer width.* Graph all-reduce uses one block of 256 threads below
  32 KiB, 512 below 128 KiB, and 1,024 for larger payloads. Wider blocks expose
  more system-memory loads while keeping the placement proof and canonical
  rank-order arithmetic unchanged. The
  four-node study
  records the payload latency sweep and serving validation.
- *Slot ownership without requests.* Graph posts carry no `BusRequest`,
  but the SendSlot/credit machinery is request-shaped — a per-window
  carrier request (unregistered, `is_collective`) gives the posts owners so
  credits recycle slots exactly like eager flights; completion is the
  walk's business, not the carrier's.

Two ordering rules prevent incomplete posts and stale slot state:

- **Completion does not imply posting is finished**: the
  kernel's fold waits on the *peer's* doorbell, not this side's own post,
  so a fast peer can stamp `done` while this engine's pair is still
  ring-deferred. The walk requires the posting mask complete before it
  advances — advancing first strands the peer's kernel on a doorbell that
  never comes (measured: 131/132 posts with the peer's last generation
  spinning 5 s on the missing one).
- **Quiescence at adopt**: every kernel of the previous window exited
  (walk complete implies every claim acked), so every latency door cell
  reads consumed. An unconsumed doorbell there freezes the ring-ordered
  recycle; the receive queue then drains over the next wrap and the
  wrap's last sender RNR-retries forever — a once-in-~30k-generation
  stall observed once, unreproduced in ~40k generations since, and
  watched by a standing adopt-time quiescence note plus the per-flight
  stall microscope (failure-only, in-tree).

Measured over two fabric nodes (TP=2, 12-collective steps, decode-scale
GEMM stand-ins between the nodes): eager p50 33.6 µs per collective
(submit→wait); replayed step p50 357 µs = **29.8 µs per collective
including the inter-node compute stand-in** — the per-collective host
submit/launch cost amortizes to near-zero, and the step pays one arm +
one finish for all twelve collectives. The wire floor (measured 2.4–2.7
µs one-way) is what remains.

**The mixed era (M6 Stage 4d).** The era as first shipped was exclusive:
once a session opened, eager collectives were rejected for the bus's
lifetime — unlivable for serving, where prefill's bulk folds and the
eager pick must run BETWEEN decode windows. The interface is one generation
counter: `graph_replay_arm` reserves its window's G generations from the
same `ctl_seq_counter` eager pickups increment, so execution order equals
generation order across eras and every staging-ring reuse fence holds
verbatim (those proofs only ever needed monotonic numbering). Eager
collectives are rejected only while a session RECORDS or a window is
ARMED (arm .. finish); every gen→cell mapping is window-relative
(`(gen − adopted_first) % G` — the first mixed-era run stalled on the
absolute form). The counter is 32-bit; an arm that would cross its top
fails the era loudly (restart before the generation counter wraps). Session
discipline: one forward thread for arm/finish/eager submissions.

**Model graph capture.** The model records its layer walk with a
`GlmGraphRecordReducer` at each boundary. The producing GEMV writes a
stable device buffer; the recorded collective kernel copies it into the
generation's staging row, hashes it and signals readiness for peer sends.
Host inputs use pinned, device-mapped staging read by upload kernels, or
device buffers written by the preceding replay.

GLM's plain step contains 90 boundary collectives. At depth 1, the draft
block and picks bring the speculative step to 94 collectives. Counts and
capture budgets differ for the other families. The bus permits up to
`kBusMaxGraphGens` recorded nodes per variant.

Every capture passes `check_decode_graph`. Memcpy and memset nodes can
form copy-engine dependency cycles when ranks share a process; uploads
and resets therefore use kernels. Kernel and empty nodes are allowed,
with a bounded host-node allowance declared by the model for operations
such as Qwen's mapped n-gram gather. Event-record nodes are rejected.
The failure analysis and reproducer are in
[the graph-stall investigation](docs/batched_mtp_graph_stall.md).

Eager and graph collective kernels retain separate implementations.
A prior shared-body refactor produced incorrect optimized code; changes
to either path need their protocol and numerical tests. Persistent
consumers in test harnesses need separate streams, and all consumers must
quiesce before pinned memory is freed because `cudaFreeHost` can
synchronize the device. Harness teardown therefore calls `quiesce()`
on both sides before `stop()`.

### 6.3 The collective: one-shot all-to-all all-reduce

The M5 deliverable-3 primitive is a one-shot all-to-all all-reduce over the
latency pool: every rank sends its full hidden vector to every peer
simultaneously — all stripes are postable the moment the collective is
issued, the W−1 wire transfers run in parallel — and one per-collective
kernel folds the W vectors locally (bf16 loads, fp32 accumulation in
canonical global-rank order: rank 0's vector first, always, so every
rank computes the identical chain and all destinations agree bitwise —
per-rank orderings could differ in the last ulp and diverge replicated
state; the host oracle mirrors the same chain and verifies exactly).

The recorded alternative, recursive doubling, was rejected for this class:
its round-j payload is round-(j−1)'s *reduced output*, a data dependency no
side can pre-post — every round would pay the full
GPU-fold → host-flag → post → wire → doorbell chain serially, exactly the
host round trip the per-collective design removes. At TP=4 one-shot sends
3×8 KiB where doubling would send 2×8 KiB; against a 196 Gb/s fabric that
"redundancy" is noise, and it buys a single dependency-free posting wave.
Recursive doubling (more precisely reduce-scatter + allgather) remains the
choice for large buffers where link bandwidth binds — the prefill striped
bulk class, where the term sizes are MiB, not KiB.

The three interfaces, in launch order:

- **Staging (GPU → engine).** The per-collective kernel is also the stager:
  it writes the device source vector into each peer's claimed send slot
  (pinned LPDDR, zero-copy), `__threadfence_system`, then publishes a
  per-peer ready bit in a pinned control cell (system-scope release). The
  engine's collective pass acquire-loads the bits and posts payload+doorbell
  SENDs — the same handoff the forward integration will use when the
  producing GEMM writes slots directly. The wire protocol is unchanged:
  an all-reduce stripe is an ordinary latency-class message.
- **Inbound (NIC → GPU).** The kernel scans each peer's latency doorbell
  cells across all lanes; `doorbell.seq != ack.seq` marks an unconsumed
  message (the ring/credit discipline guarantees at most one per peer per
  outstanding collective). It claims by publishing the standard ack —
  hash = fold of the received payload, publish-last seq release — so the
  engine's recycle and credit passes run byte-identical to harness
  traffic. The engine's doorbell-CQE `expect_seq` validation catches any
  contract violation loudly.
- **Completion (GPU → engine → waiter).** The kernel publishes
  `{ctl_seq, status}` into the control cell (release) after the reduce;
  the engine's pass sees it, completes the request (the single completion
  authority, same cv semantics as `send()`), and the waiter runs one
  `cudaStreamSynchronize` after waking so cross-stream consumers of the
  destination are ordered. Credits still flow receiver → sender for slot
  recycling, but they are off the collective's critical path entirely —
  completion no longer waits for the credit round trip (the ~17 µs
  harness p50's second half).

v1 restrictions, all deliberate: at most one outstanding collective per
bus (decode is dependency-serialized layer to layer); `launch_consumers=
false` (persistent harness consumers would race the per-collective kernel
for doorbell claims); no other latency traffic while a collective is in
flight — enforced: once a bus enters collective mode, `send()` is closed
(a harness message would be claimed and folded into a peer's reduce: the
silent-corruption class, rejected loudly instead). Failure paths: the
kernel carries its own cycle deadline and exits through one common
post-scan barrier (the persistent-kernel deadlock lesson), the engine
watchdog fails the request and poisons the control cell so the kernel
exits promptly, and a lane failure completes the request with the legible
lane error. The slot that a failed request staged is freed by the normal
credit/owning-reference machinery — a late credit after the waiter reaped
never corrupts ring state.

Two ordering rules the TP forward integration taught (both were bugs):

- **Completion clears before it wakes.** The flight state (claims,
  posted stripes, the single-outstanding gate) must be fully reset
  BEFORE the request is completed — completing wakes the waiter, and a
  waiter that submits its next generation before the engine's cleanup
  races the single-outstanding check. Symmetrically, any path that
  reaps a collective out from under the engine (watchdog expiry, lane
  failure) must clear the held flight, or the bus rejects every later
  collective forever.
- **Allocation-phase device syncs never overlap a spinning collective.**
  `cudaMallocManaged`/`cudaFree` and device-wide syncs are whole-device
  barriers; a rank still constructing its model while a peer's first
  collective kernel spins on doorbells deadlocks the process (the
  kernel waits for the constructing rank's post; the constructing
  rank's allocation waits for the spinning kernel). The model
  preconstructs every layer object at construction (no allocation inside
  the forward), and TP runners barrier cluster-wide after construction
  before any forward begins. Post-startup the shape is safe — engines
  post from free threads, so staggered per-layer loads and in-flight
  collectives coexist by construction.

Three more ordering rules, all measured into existence by the bulk
machine's bring-up (§6.3's striped reduce-scatter + allgather):

- **Claim only your segment's ring window.** The bulk doorbell rings are
  flight- and phase-agnostic FIFOs and the shard geometry guarantees
  ranks do NOT progress in lockstep — a rank whose shard ends in segment
  0 enters allgather while its peer still folds reduce-scatter. The
  receiver's kernel derives each arrival's ring-lifetime index j from
  the doorbell itself and claims exactly [base, base + this lane's
  stripe share); everything else stays unconsumed for the kernel whose
  window contains it. Eager claiming acks a future segment's doorbell
  away from its owner and both phases deadlock on the loss.
- **Done does not imply posted — and neither does TX retirement.** A
  zero-arrival segment kernel (empty receive window) stamps done while
  its own outbound stripes are still being posted; the advance gate
  requires the posting drained AND the doorbell CEs retired before the
  next segment launches, or the launch's staged-counter reset strands
  unposted stripes with the release condition inverted forever.
- **The ack certifies consumption, not arrival.** The RS fold reads
  payload slots in the consume pass after the claims; acking at claim
  time returns the sender's credit early, and a sender a segment ahead
  wraps the 8-deep ring inside one claim-to-exit gap, DMAing new stripes
  over a fold input. Acking after the fold makes the credit gate close
  the race by construction — and the scan must skip the kernel's own
  claims meanwhile, or a re-presented claim steals the shared CAS slot
  from a fresh doorbell in the same warp, forever.

- **Done does not imply posted — the one-shot form** (2026-09-05). The
  one-shot kernel stages, releases its ready bits, claims, folds and
  stamps done; when every peer has already posted, all of that takes
  ~20 µs and fits between the engine's two reads of the control cell.
  The pass read the ready bits first and the done stamp second, so a
  kernel that finished in between had its flight completed with this
  rank's own stripe never posted — the peers' kernels waited on it
  forever and this rank's next generation parked behind their
  generation gate (glm_tp_test's two-rank loopback, once in fifteen
  runs: "launched" then "done after 18.5 µs" with no "ready" between,
  the packet counts one stripe short). The pass now reads done first
  (a pass that sees the stamp then sees the bits, by release/acquire
  and kernel program order) and refuses to finish a reduced flight
  before every peer's stripe is out; `bus_test`'s
  `scenario_allreduce_done_before_posted` injects a 300 µs sleep between
  the two reads on rank 0 (`BusOptions::debug_pass_delay_us`) and fails
  within seconds on the old ordering.

The bulk kernel is a cooperative grid (2026-09-05). Sixteen blocks,
co-resident by `cudaLaunchCooperativeKernel`'s contract (the launch fails
rather than deadlocks when it cannot co-schedule; two such grids run
concurrently, which the loopback test worlds need), with grid barriers
between staging | claims | consume rounds | acks. Everything that scales
with bytes runs over the whole grid in 16 KB tiles of 16-byte vectors —
the outbound staging, the RS fold, the AG landing — while the doorbell
claim loop (the shared-CAS discipline) and the deferred ack flush stay in
block 0; the claim records live in a device-resident `BusBulkScratch`.
The placement proof (a payload folds to its door's hash before anything
consumes it) moved from the claim into the consume pass: every tile
hashes the words it reads, the per-(peer, stripe) totals combine by
atomic XOR, block 0 proves each stripe between rounds and a stripe read
before its placement was fully visible is re-folded next round (the fold
and the copy are pure functions of their inputs); no ack and no done
stamp until every consumed stripe has proved (`BusStats::bulk_gate_redos`
counts the redos — zero in every measured run).

The staging tiles fold each outbound stripe. Block 0 publishes the hash
before advancing the staging row's readiness counter. Reduce-scatter
uses a separate row for each peer's shard. Allgather stages the local
shard and its hashes once in row zero for all peers, including in the
gather phase of bulk all-reduce. Each lane registers the whole arena
and keeps its own send credits. A staging bank is reusable only after
every lane has retired its sends from that bank.

Senders are paced in software (`BusOptions::bulk_pace_gbps` per (peer,
lane) QP — derived at bus start from the slowest lane's port rate as
port / ((W − 1) × lanes) × 0.85, 28.3 Gb/s on the four-node 200 Gb/s
fabric, overridable with `--bulk-pace-gbps` on dgpp-serve and
glm_gen_check, 0 = unpaced; `bulk_inflight_per_lane` bounds the window
and the posting order rotates per sender). The sweep put the loss knee
between 80 and 120 Gb/s per QP with throughput flat from 28 to 120, so
the derived value sits at the low end of the flat region with ~3×
headroom. The one-block kernel had throttled
every sender to ~1 GB/s; the grid let three 200 Gb/s senders burst
whole rings at one 200 Gb/s port and the switch dropped packets — RoCE
sequence errors, adaptive retransmissions, CNPs, 16 MiB all-reduces
bimodal at 2.4 or 30–56 ms (`scripts/roce_counters.sh` reads the
counters around a run). The NICs pace raw-packet QPs only, so the engine
spaces a lane's stripe posts by len / rate: six inbound QPs at the cap
stay under one port even when the ack timing aligns every sender on the
same receiver. Measured on the four nodes (`glm_gen_check --bulk-bench`,
p50): 2 MiB 0.30 ms, 4 MiB 0.53, 8 MiB 1.07, 16 MiB 2.17, 32 MiB 4.45 —
10.5–11 GB/s of wire traffic per rank, against 2.6 / 5.2 / 11 / 22.5 / 75
before the grid.

Measured (fabric, bitwise-verified against the canonical-chain oracle):
TP=2 p50 37.6 µs, TP=4 (full mesh) p50 ~44 µs, submit→wait, credits off
the critical path. Kernel-internal spans are ~6 µs staging, ~6 µs doorbell
claim, ~10 µs fold+reduce; the kernel launch (~10-30 µs) is the fixed
cost that graph capture (§6.2) amortizes in the decode path. Two
scheduling lessons from the bring-up, both now engine policy: the idle
branch's `sched_yield` was a hot-path syscall that cost ~2.2 ms of poll
latency per idle stretch (fixed: a genuine hot spin whose 50 µs sleep
tail is a power courtesy, never a latency mechanism), and bare
condition-variable waits pay a CFS-timeslice wake against the hot
engine (fixed: spin-then-futex on a release-published done flag — spun
before the mutex, since spinning under it deadlocks the completer). The
same fixes took the harness send path from 16.5 to 12.1 µs p50. The
engine also never sleeps once a graph is recorded, because the scheduler
gives a sleeping engine's core to another thread and the wake-up then waits
out that thread's timeslice. A quiet engine parks on its kick word instead
where the CPU has `WFET`, which keeps the thread on its core, and polls
elsewhere. Threads that wait for a word the engine or the GPU publishes
park on that word in the same way (`src/common/cpu_wait.hpp`). The engine
pins itself to a fast core (the GB10's big.LITTLE mix put it on an A725 at
times).

**What a kernel may believe about NIC-written memory (the pick-path race,
2026-09-01 — three bugs deep, all in the record):**

- *A doorbell does not certify its payload — for a kernel.* RC's CQE
  ordering protects the ENGINE (the CQE consumer); a kernel polling cells
  saw ctl-correct doorbells beside payload buffers still holding stale
  bytes, and folded garbage. Every doorbell therefore carries a 64-bit
  FOLD of its payload (`StartSlot.hash`; the sender's engine hashes the
  staged row it posts), and every collective kernel — latency, graph and
  bulk — spins until the payload folds to it before consuming. The fold
  is positional (`(word + position + 1) · golden ratio`, XOR-combined):
  the first XOR fold cancelled on uniform payloads and let a stale
  `bf16(2.0)`-fill pass as an all-zero broadcast.
- *Plain loads of pinned memory cache.* The GPU's plain loads of pinned
  sysmem allocate in its caches and the NIC's DMA writes never snoop them:
  the first spin pass fetched the pre-arrival zeros and every later read
  hit the cache, forever (a 56 s spin beside a payload the CPU could see
  complete). The doorbell polls always worked because `flag_load_acquire`
  is a system-scope atomic; the payload reads never had the discipline.
  EVERY kernel read of NIC-written memory — door fields, gate words, the
  fold's peer vectors, the bulk copies and exit fold, the claim records —
  is a system-scope atomic load (`sys_load_u16/u32/u64`). This was the
  mechanism of the original fabric pick corruption AND, almost certainly,
  the gen-1825 "sent-but-never-received" wedge family.
- The gate fires in production: 1–2 waits per scheduler smoke, thousands
  under the hostile racer (`bus_small_repro --pick-race`, loopback and
  fabric, an exact oracle after every collective under injected skew).
  Telemetry stays in the ctl cell (waits/spins + three claim records with
  door len/seq/hash); the STALLED dump prints the kernel's actual claimed
  cells beside the engine's own CPU fold.

Consequences upstream: the pick scratch is pinned (`cudaHostAlloc`), never
managed — a `cudaMallocManaged` buffer shared across loopback rank-threads
on one 2 MB UVM page is the documented concurrent-access race and hid
behind this bug for a day; and the readback invariant (a decoded broadcast
must equal the locally computed winner; today the digest group, §9) is
what turns any surviving corruption into a loud, located failure.

**The claim gaps (2026-09-19).** The decode timeline's `skew` had been read
as the peers' arrival spread ("jitter, not structure"). The window log's
`graph window claims:` line — the gaps between consecutive claims of one
generation, in claim order — says otherwise: on the four-node GLM-5.3-Flash
step the gaps were pinned at 7–10 us (80–85 % of them, none under 5 us) on
every rank. A claim round is a scan of system loads over the doorbell
cells, a gate pass over the payload and an ack; the graph kernel elected
one cell per round, so three co-resident doorbells paid three rounds back
to back, two of them inside `skew`. `bus_allreduce_graph_kernel` now runs
one election per peer per round and gates every claimed peer behind a
single scan (the eager kernel keeps the one-cell election): a quarter to a
third of the gaps fell to 3–5 us, the collective 43.8 → 41.6 us, results
bitwise (the fold is the canonical chain either way). What remained inside
a round was the gate pass itself (~4 us per peer at 16 KiB, one peer at a
time) and everything a round serializes around it.

**The interleaved gate (2026-09-19, same kernel; `DGPP_BUS_GATE=sequential`
keeps the per-peer gates).** A round of the graph kernel is a chain of
system-load round trips, each of which the other 255 threads wait out at a
barrier, so the work was to take round trips out of the chain — the gate's
arithmetic was never the cost:
* the round's co-claimed peers are gated by ONE pass
  (`block_fold_payloads`: every pending row folded — and staged — with the
  peers' loads interleaved, four per peer in flight, one barrier) and acked
  together; a lone claim takes the sequential gate's very pass. At two
  loads per peer the joint pass was two round trips — as long as the passes
  it replaced — and the collective did not move;
* the claimant reads the rest of its door — `{seq, len, ctl}` and `{hash}`,
  the first two 16-byte vectors of the one cache line the sender's doorbell
  DMA wrote whole — in ONE round trip behind its `seq` acquire, where the
  sequential gate pays a dependent load each for `ctl` and `len` and two or
  three more on thread 0 for the hash and the claim record;
* thread 0 looks for the engine's poison (`done_seq`, a system-scope
  acquire) every eighth round instead of every round, the last claim ends
  the wait without another round, and the open gates are derived on every
  thread from the settled elections — one barrier fewer per claim.
Rank 0's collective on the four-node GLM-5.3-Flash step (16 KiB rows): 40.9
-> 35.7 us (handshake 15.3 -> 14.5, skew 16.4 -> 13.7, fold 5.5 -> 3.9), the
co-claims' gaps under 3 us and a round 5-7 us where it was 7-10. The fold is
the canonical chain either way: transcripts identical. Long rows (48-64
KiB, three and four live requests — past the 80 KiB staging budget, so the
fold re-reads the NIC-placed rows) are level with the sequential gate: the
shorter rounds' gain (handshake + skew 55.8 -> 51.9 us) goes back in an
unstaged fold that re-reads rows whose loads have only just been issued
(12.3 -> 16.6 us); taking those rows peer by peer inside the pass was worse
(77.4 us: the first ack waits for all three) and was reverted.
`benchmarks/micro/uar_probe.cpp` records that the GB10 does map an mlx5
doorbell page for device access (`cudaHostRegisterIoMemory`), the
precondition of a kernel-rung send doorbell (~3 us of each handshake: the
engine's notice and post).

**The prefill fold overlap (2026-09-19, GLM-5.3-Flash).** A prefill chunk's
two bulk folds per layer were 15–17 % of its GPU time with nothing beside
them. A chunk of 1024 rows or more runs each KDA layer's attention site in
two row blocks: block A's fold (`BoundaryReducer::begin_async`, the bulk
machine's submit without its wait) is in flight while block B's site
computes — the recurrence and conv state carry from A to B as across a
chunk cut — and the FFN site's fold of block B while the next KDA layer's
block A computes; the FFN site keeps the whole chunk (its experts are read
once per chunk). Every kernel of a KDA site is row-independent, its state
carries bitwise, and its Lt projections take the chunk's algorithm
(`CublasLtGemm::set_plan_rows`), so the walk is bitwise the unsplit one —
checked at production scale with the asynchronous folds (2K–30K prompts:
first tokens, transcripts, MTP passes and acceptance identical). A DSA site
in row blocks is not (the same A/B moved transcripts, as any change of the
chunk cuts does), so the DSA layers keep their sites and both folds whole:
37 % of the fold bytes are hidden instead of 50. Cold prefill −5.2 / −4.7 /
−3.9 % at ~2K / ~8K / ~32K. `DGPP_PREFILL_OVERLAP=off` restores the unsplit
walk.

## 7. Attention and state semantics

### 7.1 KDA

The reference state contract is:

- recurrent state: FP32, shape per rank/layer `[16, 128, 128]`.
- merged q/k/v convolution state: activation dtype (BF16 here), width
  `conv_kernel-1`, plus speculative width when MTP is active.

The M2 implementation pins the concrete layouts (tested in
`tests/unit/kda_geometry_test.cpp` and the CUDA suite):

- recurrent state is `[local_heads, head_v_dim, head_k_dim]` with the
  K dimension contiguous — the indexing of the reference recurrent kernel.
- conv state is `[3*local_proj, conv_state_width]` BF16 with the width
  contiguous ("dim-first"), committed history in columns
  `[0, conv_kernel-1)` and the speculative reserve after it — used since
  M8 by the multi-row verify (§9), whose rows but the last also leave
  their post-row snapshots in `spec_conv_`.
- the fused in-projection row is `[f_a | g_a | q | k | v | b]` — the two
  replicated shards lead so the strided f_b/g_b GEMM inputs land on
  16-byte-aligned column offsets (cuBLASLt returns wrong results, not
  errors, for misaligned strided activations).
- the merged q|k|v conv weight is `[q(all heads) | k | v]` along channels,
  so a TP rank's slice is assembled per-section, not as a contiguous
  prefix.

Across 34 KDA layers this is 34.0 MiB of recurrent state per rank/request.
The committed three-position convolution history is 1.20 MiB. A three-token
draft reserve adds another 1.20 MiB, producing a fixed 36.39 MiB mutable slot
per rank/request. V1 snapshots copy that whole fixed-width slot (the
speculative suffix is zeroed/ignored), so the same conservative 36.39 MiB
figure drives admission and prefix-cache capacity—not a BF16 recurrent-state
estimate.

Prefill uses a pool-aligned chunk size (initially 2048 tokens) and carries the
exact final recurrent and convolution states between chunks. Decode mutates a
request's committed state only through the transaction described in §9. One
shared implementation of the recurrence serves both: chunk boundaries
round-trip the FP32 state through memory exactly, so chunked and unchunked
prefill agree bitwise on the recurrence path; residual differences in the
full layer come only from bf16 GEMM outputs that differ by ulps across
chunk-size-dependent cuBLASLt algorithms.

### 7.2 DSA/MLA and `index_kpool`

`index_kpool=4` means one compressed index entry for each four input tokens,
not one selection every fourth prefill chunk. Each query scores pooled entries;
the implementation selects pools, expands them back to token positions, and
includes the valid incomplete tail as required by
`index_kpool_always_select_tail=true`.

Requirements:

- cache block sizes and internal chunk starts are multiples of four; a final
  chunk may end with one to three tokens in the persistent incomplete tail.
- `select_k = index_topk / index_kpool` must be a **power of two** — the
  bitonic select/expand networks have no fallback shape (a select_k=6
  experiment silently dropped every selected pool; rejected at layer
  construction since).
- `num_heads` must be a **power of two ≥ 4** — the absorbed-attention
  kernel's head-group tiling partitions 64 lanes; heads=2 produced
  1e33-scale output garbage with *correct selections* (bisected through
  the CI machinery; 4/8/64 heads pass). Rejected at construction since.
- the in-progress tail persists across prefill chunks, decode steps, MTP
  verification, prefix attachment, and cache transfer.
- causal masking and deterministic tie-breaking operate on original token
  positions after pool expansion.
- top-k parity is tested against the reference implementation, including
  lengths 0–7 around pool boundaries and a partially rejected MTP step.

At 300,000 cached tokens, the replicated per-rank DSA budget is approximately:

| component | calculation | bytes/rank |
|---|---|---:|
| MLA latent | `300k × 11 × 512 × 2` | 3.379 GB |
| pooled index | `300k × 11 × (128 FP8 + 4 scale bytes) / 4` | 0.109 GB |
| incomplete tails | `11 × 4 × (128 K + 128 gate) × 2` | 22.5 KB/request |

The base cache total is therefore about 3.49 GB/rank plus block tables,
allocator metadata, and alignment—not 4.2 GB cluster-wide.

The M3 implementation pins the concrete layouts and the selection spec
(tested in `tests/unit/dsa_geometry_test.cpp` and the CUDA suite):

- the index K cache is **planar** — FP8-E4M3 rows `[slots, 128]` plus FP32
  scales `[slots]`, one slot per pool. The reference's packed 132-byte pages
  exist for a DeepGEMM `block_kv` constraint this engine does not inherit,
  and packed rows would misalign every other 128-byte streaming read.
- the latent cache is `[token_slots, 512]` rows in the configured storage
  format (`engine.kv_dtype`, 2026-09-06): BF16 by default, or fp8 (e4m3
  codes with one FP32 scale per row) or fp4 (e2m1 codes, two per byte, in
  blocks of 16 with an e4m3 scale per block over the row scale; the row
  padded to 16 bytes). The append kernel quantizes a row as it lands and
  the attention kernels dequantize a tile into bf16 shared memory as they
  gather it, so the math past the load is the bf16 kernel's; the index
  cache, the tails and the selection are the same in every format. One
  shared block table per request serves both caches (block = 128 tokens =
  32 pools, so token block *b* and pool block *b* are the same entry —
  prefix attachment shares both by reference, §8).
- the tail is a per-request ring `[2, kpool, 128]` BF16 — raw K at half 0,
  gate at half 1, ring slot `pos % kpool`. Completion reads the ring with the
  current token overriding its own slot (which still holds one stale pool's
  stash — the reference's `is_current` rule); the stash happens *after* the
  completion read.
- visible pools for a query at position *p* are `floor((p+1)/kpool)`; the
  incomplete tail is never scored, only appended. Sequences with
  `visible <= select_k` degenerate to dense causal selection through the same
  code path.
- selection is pinned as: the `select_k = topk/kpool` pools with the highest
  fp32 logits, exact ties to the **lower pool index**, output ascending in
  pool index. The composite sort key `(~sortable_fp32 << 21) | pool_idx` is a
  total order, which makes the selection deterministic on any correct
  implementation. The reference's radix path is `atomicAdd`-ordered at exact
  ties; this pin matches its deterministic path. Finite logits are assumed —
  real quantized cache rows are always finite (the saturating encoder never
  mints NaN).
- the **decode select is fused**: one kernel streams the blocked index cache,
  computes pool logits inline (warp per pool, lane per head, contraction-proof
  `__fmul_rn`/`__fadd_rn` arithmetic so the host oracle's logit parity — and
  therefore position parity — is bitwise), keeps a running top-`select_k` in
  shared memory, and merges block partials with a last-block reduction whose
  counter self-resets. Fixed grid, grid-striped over device-visible counts,
  zero logits materialized: the whole decode path is CUDA-graph capturable.
  Prefill instead materializes per-(row, head) fp8 dots through the IGemm
  interface (FP8×FP8→F32, unit scales, K-cache reads amortized across query
  tiles) and runs the same streaming selection over the dot buffer.
- **the dense prefill regime** (2026-09-05): while visible pools
  floor((p+1)/kpool) ≤ select_k = topk/kpool, every visible pool is
  selected and the tail appended — the query attends to tokens [0, p]
  exactly — which holds for every position ≤ kpool × (select_k + 1) − 2
  (2050 at the checkpoint's geometry): the whole prefill of a prompt up
  to the 2048-token chunk, and the first chunk of a longer one. Those
  rows run `attn_dense_kernel`, a flash-style kernel over 32 (row, head)
  M-rows per block — bf16 `mma.sync` for S = Q̃·Lᵀ and for P·L with a
  32-token latent tile shared by all 32 M-rows, the FA2 online softmax on
  the C fragments (denominator unrounded, probabilities rounded to bf16
  as the split kernel pins), causal masking per M-row, the split kernel's
  (m, l, c) partial layout so `dsa_attn_combine` is shared — in 128-row
  tiles split four ways; rows past that position keep the per-row split
  kernel over their selection. Tolerance-equal to the split kernel (the
  tensor core's summation order), deterministic; gated against it and the
  host oracle at 64/16 heads × 512/256 latent. 82 KB of shared memory, one
  block per SM (this device caps a block at 99 KB and an SM at 100 KB).
  Where the split kernel spent 318 µs per eight rows per layer (a
  2048-token prefill: 0.9 s of attention), the dense kernel spends ~360 µs
  per 128 rows. Past that position the SAME kernel runs over each row's
  selected list (`dsa_attn_listed`, round 8): a 16-row slab is one query
  row at local_heads ≥ 16, so each slab walks its own list into its own
  16-token latent tile and the two slabs run to the longer one's tile
  count — no union of selections, no membership masks; gated against the
  split kernel on arbitrary lists with repeats and against the host
  oracle. Before it a chunk past position 2048 spent 1.8 s in the per-row
  kernel (every row carrying the full 2048 selected tokens); after, 170
  ms, and a 2048-token chunk costs the same whether dense or sparse. The
  absorb and vout projections around it are tensor-core kernels too at
  ≥ 16 rows (round 7): absorb bitwise its warp kernel, vout carrying its
  fp32 input as a three-way bf16 split (the full mantissa; only the
  summation order differs); decode keeps the warp kernels.
- MLA runs absorbed: `q̃ = W_uk^T q` (bf16 GEMM rounding), scores
  `q̃ · latent` in fp32 with split-KV online softmax — the running max lives
  in per-lane registers fed by butterfly group reductions (no shared running
  state to order), probs round to bf16 for the `c` accumulation while the
  denominator stays unrounded, and the output is v-absorbed
  (`out_h = W_uv_h · c_h`). `kv_b` is consumed in the checkpoint's
  interleaved per-head layout.
- the power-of-two fp8 scale is computed by exact bit manipulation (smallest
  `2^n >= absmax/448`, exact powers mapping to themselves) rather than
  `exp2f(ceilf(log2f(v)))`: the fp32 libm form can round across a
  power-of-two boundary on near-tie inputs and clamp the row, and glibc and
  libdevice also disagree by ulps there. The exact form matches the reference
  except on pathological near-power-of-two magnitudes, where the reference
  clamps and this engine does not.

Layer-phase pins (the orchestration above those kernels):

- `DsaStatePool` owns all 11 layers' caches as five arenas (six with a
  quantized latent format's row scales `[layers][token_slots]` F32) — latent
  `[layers][token_slots]` rows in the cache's format, planar index K
  `[layers][pool_slots][128]` FP8, index scales `[layers][pool_slots]` F32, tails
  `[layers][requests][2,kpool,128]` BF16, and one shared block table
  `[requests][blocks]` INT32 — every region 256-byte aligned. Block
  management is host-side (LIFO free list; growth uploads only the new table
  slice on the caller's stream; growth is transactional — admission control
  per DESIGN §9 must guarantee capacity before the decode hot path, which
  cannot check device-side positions). Released blocks are not scrubbed: a
  new owner rewrites every row it reads before any consumer touches it.
- `DsaLayer` shares one scratch buffer across all DSA layers (they run
  sequentially on one stream; per-layer scratch would multiply the footprint
  by 11 for zero benefit), sized by `scratch_bytes()` with a dot budget that
  bounds prefill's materialized fp8 dots — query tiles shrink to fit,
  trading K-cache re-reads for a bounded footprint. Prefill grows block
  tables itself and throws on pool exhaustion (a control-path operation);
  decode requires the tables to already cover every position a captured
  batch will write. The decode path is CUDA-graph capturable end to end.
- the near-tie contract for cross-implementation selection comparison:
  logits from tensor-core GEMMs differ from any sequential oracle by ulps
  that can flip the rank-select_k cut when two pools sit within that noise.
  Divergences are certified, not tolerated: the audit re-derives the spec
  selection from the device's own inputs (bitwise, including the actual
  dot buffer) and requires the swapped pools to straddle the boundary
  within the measured per-row noise. Device-vs-device comparisons (same
  GEMM outputs) remain bitwise — that is the reproducibility contract
  serving relies on.
- decode performance pins (GB10, 48 SMs): native hardware e4m3→f16 and
  bf16→f32 conversions (both exact — bit-identical to the software codecs,
  proven by the bitwise select fuzz), split-KV attention at
  rows×32×head-groups blocks with an empty-split early exit, padded smem
  strides in the attention kernel (the natural [head][512]/[group][64]
  layout bank-conflicts 32 ways on every access), and 32-bit split key
  arrays in the bitonic networks (a u64 key spans two banks and XOR
  indexing conflicts ~16 ways). Decode at 65k context: 2.24 ms/layer, 114
  GB/s effective; the projection GEMMs alone are ~1.0 ms — 238 MiB of
  weights at the memory floor (see
  the 2026-08-28-dsa-m3-layer measurements).

### 7.3 mHC residual streams

Pinned to the transformers `Glm5NextTextHyperConnection` reference (the
semantics every prior section treats as ground truth). The residual stream
is `hc_mult = 4` parallel bf16 streams of `hidden` each; all four start as
the embedding row, and the model output is the unweighted mean over
streams followed by the final RMSNorm. "mHC" names the manifold-constrained
mixing — `scale` has 3 entries because there are three outputs, not three
heads.

Per sublayer site (attention and FFN each own one), with `n = hc_mult`:

1. **Mapping.** Unweighted RMSNorm over the *flattened* `[n·hidden]` vector
   (fp32, eps = rms_norm_eps); an fp32 projection by `fn [(2+n)·n, n·hidden]`
   plus `base [(2+n)·n]`, split `pre[n] | post[n] | comb[n·n]`, each scaled
   by its own `scale` entry:
   `pre = σ(·) + hc_eps` (stream-collapse weights), `post = 2σ(·)`
   (block-output placement, range [0,2]), `comb = softmax(·, rows) + hc_eps`
   then Sinkhorn–Knopp toward doubly stochastic — one column pass, then
   `sinkhorn_iters − 1` row+column passes, every denominator adding
   `hc_eps`.
2. **Collapse.** The sublayer input is `Σⱼ pre[j]·streams[j]` (fp32
   accumulate, one bf16 round).
3. **Update.** After the sublayer produces `h`: `streams'[i] =
   bf16(bf16(post[i]·h) + bf16(Σⱼ comb[j,i]·streams[j]))` — post and comb
   are rounded to bf16 *before* the products, with intermediate roundings
   exactly as shown. The engine reproduces this choreography bitwise
   (kernel and oracle share it); deviation from it is a semantics bug, not
   a tolerance question.

The whole mHC pipeline is replicated on every rank (§5.1's "norm + mHC"
row): sublayer outputs are all-reduced first, so the stream state never
leaves the replicated region. The engine kernel computes the norm and the
24-logit projection in fp32 (fixed reduction order), applies
sigmoid/softmax/Sinkhorn in registers, and pins `hc_mult = 4` the way the
DSA kernels pin Hadamard-128 — widen only when a real checkpoint demands
it. Parity: `glm_mhc_test` vs the double oracle
(`glm_mhc_reference`), ulp-budgeted at the bf16 rounding points, including
saturated logits, zero streams (norm-of-zero), and bitwise-deterministic
end-to-end replay.

The prefill forms of the mHC kernels (2026-09-05, round 7): at ≥ 16
tokens the dots run four tokens per block with the coefficient matrix
staged through shared memory (`mhc_dots_tiled_kernel`; the per-coefficient
form derived a token's inverse RMS in 24 blocks and re-read its streams
48 times), every thread walking the same vectors in the same order with
the same block-sum tree, so the outputs are BITWISE the per-coefficient
form's (glm_mhc_test pins collapsed, post, comb and the fused norm), and
the finish runs in-block per token; the stream update computes a
position's four streams in one thread. Decode's fused per-coefficient
form (graph-captured) is unchanged.

### 7.4 MoE routing (noaux_tc) and expert execution

Pinned to the transformers `Glm5NextTextTopkRouter` / `Glm5NextTextExperts`
reference. Router math is fp32 end to end (the config's `moe_router_dtype`
contract): logits = fp32 GEMM of the post-LN hidden (bf16 values) against
the bf16 gate rows; `scores = sigmoid(logits)`; selection ranks
`scores + e_score_correction_bias` (bias-corrected) but the ROUTED WEIGHTS
are the UNCORRECTED scores gathered at the selected ids; `norm_topk_prob`
divides by (Σ + 1e-20) per element, then multiplies by
`routed_scaling_factor` (2.5). The engine's tie rule — equal biased scores
select the LOWER expert id — is pinned where torch's CUDA topk leaves ties
unspecified. The kernel emits ids in ascending expert order, which is also
the accumulation order: the reference's `index_add` loop visits experts
ascending, so per token `out = 0; for e ascending: out = bf16(out +
bf16(w_e·y_e))`, and the shared expert (weight 1) is added last as a single
bf16 add. Deviating from that order changes bits, not just tolerances.

Experts are swiglu MLPs with ASYMMETRIC clamps: the gate clamps only its
maximum (no lower bound), `up` clamps both sides at `swiglu_limit` (10);
`act = bf16(bf16(silu(g)) · up)` — two rounding points, matching torch's
opmath. The engine executes experts through the scale-aware GEMM on the
compressed E4M3+scale weights (§4).

Two execution paths, as built:

- *Prefill* (chunk-amortized; the grouped path since 2026-09-04, without
  a host sync since the same evening): the router's ids stay on the
  device and `moe_segment_kernel` (one block, a thread per expert) builds
  the segmentation there — the (token, slot) pairs by ascending expert,
  stable in (token, slot) within one, the slot→row map, a segment table
  with every expert (empty ones included; their blocks exit) and the
  shared segment last — while the routing traces ride async copies into
  per-layer pinned staging materialized after the chunk's final sync
  (`Outputs.routes` unchanged); the host-orchestrated `enqueue` remains as
  the reference the gates pin the device path against, bitwise. Then the
  layer's rows — every routed pair in segment order, the tokens once more
  for the shared expert — are gathered at once and run as ONE launch per
  matrix over every segment (`moe_grouped_mma_kernel`, 2026-09-05: one
  block per 64-column n-tile and segment walks the segment in 128-row
  m-tiles, stages the bf16 activations and the fp8 weights — decoded,
  scaled and rounded to bf16 exactly as the dequant bridge does — in
  shared memory and runs bf16 `mma.sync` with fp32 accumulation in
  ascending k16 order, so every output element is bitwise the scale GEMM's
  tile kernel and a segment up to 128 rows reads its expert's weights
  once; the shared segment alone splits across blocks in whole m-tiles),
  swiglu over every row, the fp32 down the same way, and the per-token
  ordered accumulation in one pass (`moe_accum_ordered_kernel`: the K
  slots sorted by expert id, `__fmaf_rn` from zero, the shared row at
  weight 1, one bf16 rounding — the same chain). The device segmentation
  is three launches (a count per expert, the scan, a placement pass per
  expert with a block exclusive scan over the match flags — the
  single-block form's stable order, bitwise) and the tensor-core kernel
  reads the hidden rows through the row map instead of a gathered copy
  (2026-09-05, round 7); the prefill router's dots are tiled 16 tokens x
  16 experts per block with the per-lane order preserved (bitwise the
  warp form) while decode keeps the fused warp form. `MoeExpertKernel` picks
  the grouped kernel: the prefill and the forward run the tensor-core one;
  `enqueue()` (the reference) takes it as an argument, GEMV by default,
  because the decode slot path and the MTP module's multi-row eager rows
  are pinned bitwise against the GEMV core (`moe_grouped_gemv_kernel`:
  rows staged four at a time through the same `fp8_gemv::block_rows` the
  decode GEMV uses — which on a 2048-token chunk's ~57-row segments read
  every expert fifteen times per matrix, 3.4 s of the prefill). Before
  either the experts ran per segment through the small-M tile GEMM —
  578 µs a call on an 8-block grid — which was 3.5 of a 256-token
  prefill's 5.2 s. The expert-view table the grouped kernels read is
  uploaded per layer from a RING of pinned host tables, each guarded by
  the event its last upload recorded (`upload_expert_views`, 2026-09-05):
  one MoE layer object is rebound for every layer and the session prefill
  has no per-layer host sync, so a single pinned table was refilled with
  the next layer's pointers while the previous layer's asynchronous copy
  could still be pending — that layer then ran on the wrong experts
  whenever the host got a layer ahead (a world of one has no collective
  to wait on; the fabric's per-layer all-reduce had hidden it). The host
  waits only when it is four uploads ahead, and the copy sits right after
  the router and segmentation kernels, so the wait never drains the
  stream.
- *Decode* (`MoeLayer::enqueue_decode`, M6 Stage 4c and rounds 2/7/8):
  zero host round trips. The router leaves ids ascending per row on the
  device; a slot-ranking kernel orders the (row, slot) work by expert id
  so experts shared across rows are L2 hits; the gate+up+swiglu kernel and
  the down kernel are fp8 GEMV cores (warp per weight row, 16-byte fp8
  loads, the scale grid applied in the epilogue — `fp8_gemv.cuh`; every
  row a slot, `top_k+1` slots per row, the +1 the shared expert) reading
  the route and the expert-view table from device memory (the eager path
  uploads that table from the same guarded ring as the prefill; capture
  reads its per-slot graph tables); the down dots
  stay fp32 (unrounded) and one ordered accumulation kernel runs the
  chain — one fma per expert ascending, shared last — rounding to bf16
  exactly once as the sum leaves for the all-reduce. Since the sliced
  placement (§5.2) a rank's slice cannot reproduce the whole expert's
  bf16 per-expert rounding, so this fp32 chain is the more accurate of the
  two reachable deviations (decision with the user, 2026-09-02); the
  unsliced engine sits at max 1 ulp against the double oracle, and the
  sliced form is certified against the UNSLICED oracle with a per-element
  bound built from the partials in hand (bf16-on-the-wire's cost, the
  class the attention o_proj already pays). The expert-view tables live
  in per-graph-slot DEVICE tables uploaded once before capture (a
  binding-keyed cache was a wrong-weights factory under the streaming
  loader, whose bindings are not identity-stable — the rule stands). The
  router's select runs behind its dots kernel (last-block ticket), and
  the top-k is a warp with the exact strict-> rule (bit-identical). Both
  paths are pinned bitwise against each other by `glm_moe_test` at three
  geometries including a TP partition.

Fusions tried on the decode MoE and rejected with numbers (2026-09-03):
the accumulation behind the down kernel (+22 µs/layer — a barrier + fence
+ atomic per block over 9216 blocks), the slot ranking in the gate_up/down
prologues (+10 µs on the 9216-block down launch against a 1.6 µs kernel).
At that grid a per-block prologue is 24 waves deep; the launch it saves is
~1 µs.

Route traces (deliverable 5): the router records per-layer ids/weights in
the `DGPPTC1` format, and `tools/route_trace_traffic.py` replaces §3's
uniform-expert assumption with measured occupancy — per-token busiest-rank
experts/layer (uniform expectation 3.515), per-layer batch critical rank
for correlated routes, and the corrected critical path in GB/token. The
tool's anchors are §3's own numbers: a uniform-random trace must reproduce
3.515 experts and 7.457 GB/32.42 ms; an all-one-rank trace must reproduce
12.198 GB. A uniform trace is the null model, not evidence — real traces
come from representative prompts through the assembled model.

### 7.5 The assembled forward and the parity discipline at depth

`GlmDiagnosticModel` (M4 deliverable 1; the name predates its serving role
and stayed) runs the full text stack: embedding -> 4-stream mHC init -> per
layer [attn_hc -> ln1 -> KDA or DSA -> stream update] and [ffn_hc -> ln2 ->
dense MLP or MoE -> update] -> unweighted stream mean -> final norm ->
lm head (fp32 accumulators since 2026-09-03: `GemmOut::F32`, the same
GEMV template — the bf16 rounding of the logits was the first thing the
teacher-forced gate could see). In streaming mode one layer is resident at
a time and the KDA/DSA/MoE layer objects are REBOUND to each layer's
resident views; in resident mode every layer is materialized at
construction (§3) and the bindings are lifetime-stable, which is what
graph capture requires. The two layer norms and the final norm are the
Glm5NextTextRMSNorm TWO-rounding choreography (u = bf16(x*rsqrt); y =
bf16(w*u)) — a dedicated kernel, because the generic single-round rmsnorm
drifts the GLM path systematically. The MTP draft layer (index 45) is
loaded when `--mtp` asks for it and runs as §9's draft block; the reference
model class ignores it.

**Sessions (the incremental engine, M6 Stage 2/2b).** The layer pipeline
is ELEMENTWISE IN TIME: the mHC streams are recomputed per layer from each
token's embedding, so all temporal recurrence lives in the KDA
recurrent/conv state and the DSA latent/index/tail caches, and a stateful
step is "don't reset the state, feed one token". `session_prefill(req,
prompt)` opens a request slot (fresh state) and runs the prompt in
pool-aligned 2048-token chunks keeping state across them, returning the
last row's logits; `session_step(req, token)` runs one token at the slot's
next position (the same recurrence implementation as prefill — what keeps
cross-path noise at GEMM ulps); `session_close(req)` releases the slot's
blocks immediately (a meter that lags a retire is an admission deadlock).
Slots: `max_requests` (≤ `kDecodeRows` = 8, this model's fixed batch and the
DSA select bound; the session-core families derive their decode rows at
runtime, engine/decode_outputs.hpp) with
slot-major KDA state so one open is one memset pair; the DSA pool's
per-request tail rings are zeroed at open and the latent/index caches are
deliberately not scrubbed (a new owner rewrites every row it reads — the
pool's release contract, confirmed by the real-model gates). Rules the
gates pinned: a continuation chunk must carry ≥ kpool tokens (the DSA
tail-seed read is pinned to in-chunk rows), so a 1..kpool−1 token tail
borrows one pool from its predecessor; a plain `forward()` while any
session is open throws (the pools are shared — the corruption would have
looked like noise); every host op that moves a position pushes it to the
device mirrors (`d_session_pos_`, `d_mtp_pos_`), so the device-driven
graph (§9) always starts from the host's view. Eager decode remains
time-multiplexed. M6.6a's batched graph runs one fixed slot-major row batch:
every stateful decode kernel takes the same request-indexed map (one span per
configured slot, per-row request ids selecting the actual state slot, and
positions with −1 marking padding). `KdaRequestRows` gives KDA conv and
recurrence the map DSA already used; DSA's ring update honours the per-row id
rather than the span ordinal, and both layers write zeros for padding rows so
a padded row's block output is deterministic by construction. Snapshots use global physical-row offsets so
each request's commit can independently restore its first accepted state.
The adaptive adapter also owns one slot-specific scalar graph per request
slot. The scheduler's ordered `step_batch` still hands it every live slot;
the adapter executes those scalar variants sequentially below the crossover
or advances all slots in the single row-batched replay above it.

Parity at real depth is chaos-limited, and the curated suite is designed
around the measured facts, not around an aspiration of bit-parity:

* Module noise floors (measured, M2/M3/M4): KDA engine-vs-torch
  3.6e-3 l2, DSA ~3e-3 kept-row (fp8-indexer near-tie flips are inside
  its design), MoE expert path 0-1 bf16 ulps vs the double oracle.
* Those floors COMPOUND: a free-run 45-layer forward diverges from the
  torch reference at ~1.18x per layer and decorrelates by layer ~30
  (measured; the mHC residual stream is mildly amplifying — post in
  [0,2], Sinkhorn-normalized comb columns). No bug is involved: every
  layer's ISOLATED drift sits flat at the floor (<= 7e-3 at layer 44 as
  at layer 0).
* Therefore the real-checkpoint suite compares per-layer ISOLATED: every
  layer starts from the reference trajectory, so drift is bounded by one
  layer's floor. Kept rows (tokens whose routing did not flip) must sit
  under 2e-2; a route flip legitimately moves that token's row O(1)
  (the reference's noaux bias exists to tie scores at the selection
  boundary, so cross-implementation noise flips them). Since the M4
  close-out, every flip is CERTIFIED, not counted: the router kernel
  exports its full biased-score row, the reference dump carries its own,
  and `models/glm/route_audit.hpp` requires (a) the engine's selection to
  be the spec top-k of the engine's OWN biased scores and (b) every
  swapped expert pair to straddle the boundary within 32x the token's
  MEASURED cross-implementation noise — the noise yardstick taken over
  the experts NOT involved in the swap, so corruption concentrated on the
  swapped experts cannot hide inside its own inflation (the router
  itself is separately pinned to 5.3e-7 against the double oracle). The
  head runs on the isolated final streams: top-1 must agree on every
  token, and a disagreement must likewise certify as a boundary near tie
  (reference top-2 logit margin within 32x the measured logit noise) —
  a reduced layer budget crowds the head's boundaries, and the
  truncated-stack suite exercises exactly that.
* Free-run outputs are still REPORTED (drift curve, route agreement
  rates, top-8 margins) — they are the honest description of what
  cross-implementation bf16 inference at 45 layers looks like — but no
  free-run parity is asserted.

The first real trace (technical prose, 272 tokens) lands on the uniform
null within measurement noise: busiest-rank 3.541 experts/token (uniform
3.515), corrected critical path 7.484 GB/token vs 7.457 (+0.4%). The
§3 traffic model's uniform assumption is validated for this prompt class;
sampling other prompt classes (code, multilingual) is future work and the
tool accepts their traces unchanged.

### 7.6 Decode kernels and prefetch

Graph decode records the layer walk, collectives and token-selection
kernels into reusable variants. Its main costs are weight reads, small
latency-bound operators and collective synchronization. The recorded
GLM-FP8 T=1 run on 2026-09-03 took 31.3 ms/token against an estimated
24.5 ms weight-read floor at TP=4. See
[benchmarks](docs/benchmarks.md) for subsequent measurements.

**Dense mixed NVFP4 MLPs.** Qwen3.8-27B's mixed checkpoint keeps
channel-scaled FP8 attention/head tensors and its late MLP layers in their
native format. Small-row dense products (at most 16 rows and 17408 columns
along either matrix axis, with K divisible by 128) use a 16×128×128 decode tile.
Its three raw-weight/activation stages occupy 46 KiB, and gate/up share
one grid to fill otherwise idle SMs. On multi-node walks the attention
fold prefetches at most the gate's payload and scales. These changes keep
the same ascending-k16 FP32 dot and single global-scale division as the
production grouped kernel, which handles other short shapes. At 1024
rows and above, `fp4w_gemm` uses 256×128×64 tiles
on eight warps, two activation stages and two swizzled weight tiles in
96 KiB of shared memory. Each warp reuses its activation fragments across
64 output columns. E2M1 × E4M3 products are exact in BF16; the dot keeps
ascending-K FP32 accumulation and divides by the global scale before the
final BF16 rounding. Adjacent output columns share an aligned 32-bit
store, with a scalar fallback for unaligned views or odd tails. Long walks
use three M tiles per cache group; shorter walks use four. Resident view
tables include the MTP layer only when MTP is enabled, matching the loader's
memory plan.

**Qwen4 block-FP8 experts.** The routed experts of Qwen4-35B-A3B are
E4M3 codes under one F32 scale per 128 × 128 block, and the engine reads
them as shipped. `engine.prefill_fp8_experts` is an optional second form.
The loader re-encodes each block to a power-of-two scale
(`loaders/fp8_ue8m0.hpp`), which is the form the block-scaled tensor-core
instruction takes, and the prefill's routed multiplies then run on that
instruction against FP8 activations. The decode GEMV reads the same
re-encoded weights through a 128 × 128 copy of the scale grid
(`QuantMatrix::scales_compact`). The re-encode rounds every weight a second
time, so the setting changes prefill and decode alike, and the templates
leave it off. A DFlash2 drafter with causal layers (`is_causal`) runs the
split-key block attention with each row's span cut at its own position,
which is the form the DSpark draft uses.

**Row-independent GEMV.** The BF16 and FP8 cores use a warp per weight
row and vectorized loads. Small row batches preserve each row's scalar
reduction order. Larger decode batches split into supported chunks, so
speculative verification and occupancy changes do not change the row's
arithmetic. Weight storage uses device allocations; collective staging
uses registered pinned memory.

**Lossless 12-bit bf16 weights (`engine.bf16_weights: "bf12"` or
`"bf12+bf16"`; every template enables one of them, the binary's default is
`checkpoint`).** Over half of a
GLM-5.3-Flash step's bytes are native bf16 (the KDA projections, the lm
head), two thirds of GLM-4.7's, and a trained bf16 weight spends only ~2.6
bits of entropy on its exponent. `kernels/bf12_gemv.hpp` keeps a second
resident form of those matrices: the sign+mantissa byte plus a 4-bit
exponent code against a per-row window of fifteen exponents, the rare
weights outside it (1.5e-4) in a per-row side table, and a row with more
than 64 of those (outlier channels: 35 rows of GLM-5.3-Flash) kept bf16 —
its warp, which is one weight row, runs the bf16 chain itself. The kernel
rebuilds the exact bf16 bits in registers and keeps the bf16 core's lane
ownership and FMA order, so its outputs are bitwise `launch_bf16_gemv`'s: a
storage format, not a quantization, and served transcripts do not move.
Up to four rows stage whole activation rows as the bf16 core does; five to
eight stage them a 1024-column window at a time (16 KB of shared memory, a
barrier on both sides of every restage) with the lane accumulators carried
across the windows — still the scalar chain, and ahead of the Lt algorithm
those batches took (80 → 57 us on a KDA projection, 1,400 → 940 us on the
head, at eight rows). `CublasLtGemm::register_bf12` holds the companions
and `set_bf12_wide` opens the five-to-eight-row launches to DECODE batches
only: the interface cannot tell a decode call from a short prefill chunk,
and a 5–8-row chunk (a prefix-cache cut leaves them) must keep the Lt
algorithm its transcripts went through. `Bf12Companions` (one per model)
packs each layer as it lands, owns the memory and sizes it for the plan,
and the prefetch windows ask `IGemm::resident_view` for the bytes a launch
will stream.

*Residency* (`common/bf16_residency.hpp`). Prefill GEMMs and decode batches
past eight rows read the bf16 bytes, so `"bf12+bf16"` keeps both forms
resident — 1.75 of those matrices' memory, no other cost. `"bf12"` keeps the
12-bit form ALONE, 0.75 of it:
* *Loading.* A packable matrix is a SIDE GRANT of its layer's bump
  (`LayerBump::alloc_side`): its own range of the CUDA virtual-memory API
  (`loaders/releasable_range.hpp`) instead of a span of the layer's
  `cudaMalloc`. The staging mirror, the byte formula and the resident image
  keep the grant order — an image written in one mode restores in the
  other — and only the device placement differs. As soon as a layer's
  companions exist the model returns its ranges
  (`release_packed`: unmap + release; 2 MiB granularity, the full size back
  at once), so no more than one layer's bf16 bytes ever sit beside their
  companions — the GLM-5.3-Flash loader allocates its caches BEFORE its
  weights, and a release at the end of the load would not have fitted the
  recipes this exists for. The address range stays reserved: it is still
  the key every call site holds, no later allocation can alias it, and a
  stray read of a released weight is a clean fault rather than another
  tensor's bytes.
* *Prefill.* An Lt call against a released weight expands the rows it needs
  into a small scratch first (`launch_bf12_expand`: the exact bf16 bits, at
  the device memcpy's rate — 130 us for 16.8 MB), so the algorithm computes
  what it always did. A matrix larger than the scratch slot — the lm head —
  runs in WEIGHT-row blocks under the whole call's pinned algorithm, which
  is bitwise the whole call (an output element's reduction does not depend
  on the weight rows sharing its call; blocks are multiples of 64 rows — an
  algorithm picked for an aligned n refuses a less aligned block). A short
  call (a prefix-cache header chunk, a short prompt, a busy scheduler's
  256-row chunk) is a bandwidth call, and whole-matrix expansion would
  triple its DRAM traffic: it runs 8 MiB blocks instead, so the scratch is
  written and read back inside the 24 MB L2 and only the packed bytes cross
  DRAM (the expansion's cost on a KDA in_proj: 345 -> 132 us at eight rows,
  358 -> 190 at 239). A wide chunk keeps whole matrices in two slots: the
  fold overlap's row blocks call a site's in and o projections twice and
  expand each once.
* *Decode past eight rows* (the full GLM-5.3's sixteen-row shape, GLM-4.7's
  to 32) takes eight-row packed launches — the scalar chain, tolerance-equal
  to the Lt algorithm the other modes run at that width — so a captured
  graph never touches the scratch.
Every gate is bitwise against the bf16-resident build (`bf12_gemv_test`'s
released instance with the bf16 bytes scribbled; `glm_loader_test`'s side
grants; `glm_tp_test`'s three modes on a 1024-wide fixture). Measured on the fabric against the same binary with the
key off, transcripts identical: GLM-5.3-Flash +6.0 / +4.3 / +6.4 / +6.1 %
at one to four live requests (+8.5 % without MTP), GLM-4.7 +11–12 % single
stream and +5–7 % at four.

*Format v2: the tail, and Qwen (2026-09-19).* A packed row was whole
1024-column super-blocks, which shut out Qwen3.8-Flash-Next — hidden 2560,
1536-wide slices at world 4 — where 81 % of what a rank reads per token is
bf16. Padding was not an option (2560 padded to 3072 streams a fifth more
bytes: most of the gain). The columns that do not fill a super-block now
follow the row's super-blocks in units cut by the 256-column steps they
hold (`kernels/bf12_gemv.cuh`): two full steps as [sm 512 B | exp 256 B] —
a lane owns sixteen sm bytes as in a super-block and eight exp bytes, an exp
vector shared by a lane pair — and a single or partial step as [sm 8 B/lane
| exp 4 B/lane], a vector shared by two and by four lanes. Twelve bits a
weight, every load an aligned 16-byte vector inside the row, and a row with
no tail laid out as before (k = 2560: eight loads a lane against the bf16
core's ten). The row chain itself moved to that header, as the bf16 core's
had (`bf16_gemv.cuh`), so the launches that bypass `matmul` could take it:
`launch_bf12_gemv_multi` is the twin of the multi-problem launch the GDN's
four input projections share, a problem whose matrix did not pack running
the bf16 chain in its blocks, and `IGemm::bf12_lookup` lets a layer find the
companion. Qwen's weights pack cleanly (2–7 escapes per 10,000, no raw rows,
widest row 16). The microbench on its real shapes is what decided the scope:

| shape (world 4) | cold, from DRAM | warm, from L2 |
|---|---|---|
| GDN / QSA projections, k = 2560 and 1536 | −15 to −21 % | +2 to +6 % at one row, +19 to +37 % at two |
| lm head [62080 × 2560] | −26 % | (never warm) |
| GR down [320 × 10240] | −4 to +10 % | +70 to +109 % |
| GR up [10240 × 320] | ±1 % | +56 to +76 % |

A thread here runs its ops in order: rebuilding a weight's bits is ~12
integer ops where the bf16 core spends ~3, so the packed chain is ~2.3× the
ops per FMA — invisible while DRAM is the limit, the whole cost once the
bytes are in L2. The projections and the head are read cold or half-cold and
win; the GR sites, the routers and the shared experts are read WARM behind
the prefetch windows (that is how the GR kernels run above the DRAM rate),
and the two GR shapes are latency- and scheduling-bound even cold (40 blocks
of 20 KB rows; 1,280 blocks of 640-byte rows), so they keep their bf16 form.
Packed on Qwen: the GDN's in/out projections, the QSA's q / k / v / index / o,
the draft block's and its two fc matrices, the head — 1.7 of a world-4 rank's
3.8 GB per token. Fabric, same binary, transcripts identical: world 4 +6.4 /
+3.8 / +2.4 / +1.3 % at one to four live requests, world 2 +9.0 / +6.7 / +6.6 /
+4.6 %. The family keeps both forms resident under either value of the key
(every recipe has the room; its loader grants nothing aside), and under
`dense_weights = "fp8"` the projections and the head are already block-FP8:
nothing is packed. DeepSeek (tensor-core lowering) still packs nothing.

Qwen's FP8 vocabulary-head interface defaults to GEMV; the NVFP4 deployment
templates select `engine.fp8_head: "mma"`. With MMA enabled,
it uses streaming MMA when its row count exceeds
`dense_gemv_rows()` and fits the model's configured decode-row ceiling.
This reuses each weight tile across verification rows instead of rereading
it for each GEMV chunk. Short prefill calls in that interval use the same
path; larger prefill calls retain their existing dispatch. The kernel's
shape and alignment checks still fall back when MMA is unsuitable. Weight
values and FP32 logit storage are unchanged, but accumulation order can
change. The decode ceiling bounds this optimization to the verification
shapes covered by its gates. Consequently short-prefill logits can depend on
deployment capacity; bitwise eager/graph gates must use matching decode
capacities and head settings. The setting rides the rank-0 settings record
and effective configuration digest. `engine.fp8_head: "gemv"` retains the
previous dispatch, and the BF16 head is unaffected. The
real-checkpoint numerical record
covers native one- and two-Spark deployments, the YaRN recipe, dispatch
boundaries, repeated teacher-forced scoring and short prefills.

Qwen serving prefills compute only each request's final vocabulary row.
The scale-GEMM launcher selects the kernel using the original chunk length
before narrowing execution to that row, so GEMV chunks and large tensor-core
products retain their respective accumulation orders. Grouped prefills pack
one selected row per request, including inside the decode envelope. BF16 heads
use single-row projections. All-row diagnostics keep the full head.
`DGPP_PREFILL_HEAD_ALL_ROWS=1`, set before memory planning and construction,
restores full storage and projection for comparison. The
prefill-head record
describes the regression checks across the 128-row dispatch boundary.

*Group admission is bitwise the prefills alone (2026-09-28).* The scheduler
admits cold prompts queued in the same tick as the spans of one prefill walk
(`admissible_group`, `session_prefill_group`); which tick sees two arrivals is
timing, so a span's rows in that walk must be bitwise the same prompt's cold
prefill or greedy transcripts at concurrency would depend on it. Two things
kept them apart. A cold prefill cut at every structural boundary of the prompt
(the chat template's message markers) so that a cache hit and a miss compute
the same walk; the cache's entry floor removed the snapshots below 1024 tokens
but not the cuts, and a group walks each span whole — and a DSA site is not
split-invariant. The scheduler now hands the engine only the boundaries a
snapshot can stand on (`cut_boundaries`: the cache on and the aligned image at
or past the floor), so a groupable prompt is one walk either way and a cache
hit is still the miss's walk. And a prefill chunk's bf16 head ran over every
row through cuBLASLt, whose algorithm and tile placement follow the row count;
it now runs over the mirrored rows only (the last row, or each span's last
row), gathered to the front, in the four-row GEMV form the decode head takes.
The gates: `glm_tp_group_prefill_is_bitwise_the_prefills_alone_site_by_site`
(world 1) and its world-2 twin capture the streams after the embedding and
after every attention and FFN update (`set_walk_capture`) and require every
span's rows, its logits and its eager decode steps bitwise; `glm_gen_check
--group-check-b` runs the same check on the served checkpoint across the
fabric. What still moves a transcript with the cut positions is the chunk
grid itself: a prompt longer than the busy prefill budget is cut on that
budget's grid when decode is active and on the idle budget's grid otherwise.

*Companions and the prefetch windows.* `WeightPrefetcher::add` coalesces a
window's adds and bridges holes of up to 2 MB between them — a read of
whatever lies between, which inside one layer image is a neighbouring tensor
but between two allocations can be unmapped: a released bf16 range stays
reserved and unreadable, and a neighbouring image's edge is out of bounds
(the Qwen walk's one-allocation-per-window rule exists for that reason). A
companion is its own allocation, so its view enters a window through
`add_isolated` (`add_view` picks): one launch of its own, never joined.

**L2 prefetch.** `WeightPrefetcher` runs bounded weight windows on a
low-priority side stream while the model executes collectives or other
latency-bound work. Window placement and size are model-specific. GB10's
GPU, CPU and NIC share memory bandwidth, so aggressive prefetch can delay
the collective handshake and outweigh its benefit. Tune it against whole
decode steps, not an isolated memory probe.

**MoE.** Device slot tables identify each selected expert's weight slices.
The decode path performs routing, expert products and accumulation without
host segmentation. Prefill groups rows by expert for tensor-core work.
Both preserve the accumulation rule in §7.4.

**Packed full-GLM prefill.** Int4 routed experts and int8 attention/shared
projections use `packq_gemm` from 128 prompt rows. Each 32 × 64 output tile
stages two buffers of packed weights and BF16 activations. Tensor cores
multiply exact integer codes by activations; FP32 FMAs apply the BF16
scale to each 64-element partial dot. This preserves the exact dequantized
weight values without a BF16 weight copy or per-weight rounding. It changes
summation order relative to GEMV, so the two paths use numerical rather
than bitwise parity. Grouped gate/up reads original hidden rows through
the device row map, and grouped down stores FP32 before ordered expert
accumulation. The threshold counts rows in each invocation; grouped MoE
prefill can cross it by combining several shorter prompts. C1 short prompts
and all current decode/verification batches retain the packed GEMV core.

**Graph constraints.** Copy and reset operations in the captured path use
kernels to avoid copy-engine dependency cycles in in-process multi-rank
tests. Graph validation checks node types at capture. Qwen's mapped
n-gram path declares a host gather callback; see
[the graph-stall investigation](docs/batched_mtp_graph_stall.md) for the
constraint and its current exception.

**Measurement.** Separate replay latency from tokens per replay when
evaluating MTP. Kernel timing, launch gaps, collective skew and acceptance
explain different parts of the result. Numerical changes need the
margin/loss checks in §12; greedy MTP and batch transitions retain their
bitwise comparisons.

## 8. Prefix cache

The prefix cache reuses saved session state for matching token prefixes.
`src/sched/prefix_cache.*` tracks token prefixes, ownership and eviction;
`src/engine/prefix_arena.hpp` stores model snapshots. Each model supplies
snapshot, attach and release operations, so snapshot size and cache
contents depend on its state representation.

Image-capable cache adapters also key snapshots by processed RGB pixels,
geometry and token positions, with exact comparisons after hash lookup.
Immutable image data is shared across matching entries and conversation turns.
Identity includes an image starting at the cut because an MTP snapshot can
already contain its shifted embedding. Generated continuation snapshots keep
the same identity; suffix prefill restores embeddings for remaining images.

For GLM-5.3, a snapshot contains KDA recurrent and convolution state, DSA
tail rings and the draft block's last hidden row. Complete cache blocks
are pinned by reference; a partial block is copied so the cached prefix
cannot be changed by continued decoding. Attaching copies mutable state
into the request's slot and shares the immutable blocks.

**Cuts and numerical equivalence.** The text frontend identifies
structural boundaries in prompt token IDs. Prefill cuts at their
pool-aligned positions and at the regular chunk boundaries. For GLM's
`kpool=4`, a boundary at `b` maps to
`floor(b / kpool) * kpool`. Lookup considers the new prompt's valid
cuts. With `engine.prefix_partial_hits` off, suffix prefill always starts
at a cut. An exact repeat can also use a saved prompt endpoint to recover
logits without any suffix prefill. Only the exact repeat can use that entry.

With `engine.prefix_partial_hits` on (the default), families whose cached
state consists of KV rows alone can open inside a longer memory entry
(`PrefixCache::shared`). Other families can reuse a whole memory entry
when the prompt extends it, even if its end falls between cuts
(`PrefixCache::whole`). This happens when a template places a tool result
directly after an answer. Both paths can change suffix chunk boundaries
and hence the arithmetic of prefill.

With `engine.prefill_sparse_cuts` (off by default), the scheduler keeps the
last eligible message boundary and the stops needed for a cold prompt's
snapshots, including the earlier document cut. Engines that measure a budget
from the last stop can otherwise skip a regular cut when no snapshot slot is
available. The scheduler computes these stops before slot allocation and
passes them to budgeted opt-outs too. A one-shot group cannot express an
interior stop, so requests that need one run individually.

Lookup still considers every cut. A hit at a boundary that cold prefill
skips can change the suffix chunks and the resulting arithmetic.

**Snapshot lifecycle.** A cold prefill saves its deepest reusable cut.
Prompts of at least four regular chunks also save one earlier chunk cut,
`(floor(prompt_tokens / chunk_tokens) - 1) * chunk_tokens`, when it lies
past the attached prefix and before the deepest cut. For 2048-token chunks,
this leaves 2048–4095 tokens for a changed question after the shared document.
Both snapshots use existing cuts; the final snapshot gets an arena slot
first. Short prompts and one-slot arenas retain the original policy.

A cold prefill also keeps the cut where the conversation's opening ends —
the last role marker before the first user message, behind the tools and the
system prompt — when `engine.prefix_head_snapshots` is on (the default), and
the first cut past the entry floor when that stands earlier. The next conversation
under the same system prompt, or the turn after an agent client compacted
its history, attaches there instead of prefilling the head cold. The head
cut takes its slot after the deepest cut and before the body cut; the
same walk takes them all.

By default, the scheduler publishes prefill snapshots when the whole prompt
has been read. With `engine.prefix_shared_read`, it publishes head and tools
snapshots as soon as the engine reports them taken and reaches their cut.
When the opening and the earlier document cut coincide, the scheduler
uses one head snapshot for both. A peer can then attach while the reader
continues through its suffix.

No snapshot of any kind is taken below `engine.prefix_min_tokens` (1024 by
default): a prompt shorter than the floor attaches to whatever exists but
never takes a prefill-cut, head, body, rolling or close entry. Every entry
costs the same slot whatever its position, and LRU eviction cannot tell a
45-token probe's entry from a 180K-token conversation's; a single-Spark
field log replayed under a 13-slot arena lost every turn of a 66K
conversation to three such probes per turn, and lost none with the floor.
DeepSeek's bounded prefill retains the original policy too: saving an extra
state would run another decoder span and change its computation.

The saved MTP row count determines whether a rolling snapshot at position
`P` depends on token `ids[P]`. A draft with `P` rows has already consumed
that token, just as at an intermediate prefill cut. The index checks it
before attaching or deduplicating the entry. A draft with `P - 1` rows
catches up on resume using the new suffix's first token. Each reader needs
a private copy of the block containing row `P - 1` for this write, even
when the block is full. Admission and NVMe restore reserve the same copy.

Both synchronous and resumable prefill retain ownership of an earlier
snapshot if later work fails, so cancellation/unwinding can release its blocks.

During decode, a request maintains a rolling snapshot at aligned committed
positions. At retirement, that snapshot can become a close-time entry for
the next conversation turn. Reuse requires the next prompt to contain
the same token prefix, including the rendered answer and relevant
reasoning/template content.

Cancellation may retain an existing rolling snapshot only when its position
is within the committed response prefix (prompt plus generated tokens,
excluding the pending last token). It does not take a fresh retirement
snapshot. The same prefix and lookahead checks apply to the history
that the client actually returns. Retained entries use the ordinary arena,
block accounting and eviction policy. They remain in memory so live requests
can reclaim their blocks without waiting for an NVMe spill.

MTP can commit past an aligned position in one step. The scheduler can
arm a post-row snapshot for that position; the engine reconstructs it
from speculative state snapshots and the corresponding cache references.
This prevents two-token steps from skipping every usable boundary. The
engine checks the expected position when saving the snapshot.

**Ownership and eviction.** `engine.prefix_cache_gib` sets the snapshot
arena budget per rank; zero disables the cache. The slot count is derived
from the model's snapshot size, not a fixed bytes-per-token estimate.
Startup memory planning reports bytes per snapshot, slot count, actual arena
allocation and the separate KV token capacity. Snapshot size is independent
of context length for the current families. See [cache sizing](docs/prefix-cache.md)
for the recipe audit and working-set estimates.
Entries hold references to their cache blocks, which count against pool
usage. Admission can evict the least-recently-used eligible entry when it
needs blocks or an arena slot. Entries attached to live requests are
protected, and blocks are freed only when their references reach zero.
The entry floor and the head cut are world settings like the rest of the
policy: rank 0's values ride the settings and warm records, every rank's
scheduler runs the same ones, and the journal's decision digest checks
that they did. The checked-in recipes size the arena to the memory the
node has left under the plan's headroom (see the sizing guide); the
one-node Qwen recipes keep it small on purpose, because that memory is
the page cache behind the mmap'ed n-gram table.

Image identities share immutable RGB storage across matching entries and
have a separate 256 MiB host-byte budget. An insertion that would exceed it
is skipped without rejecting the request or evicting an attached entry.
GLM and Qwen stage image embeddings in fixed storage for one image and a
bounded token window. Qwen consumes wider prefill chunks as successive
stage/copy windows. Its cursors retain their image borrows across yields,
while the model's image state is scoped to each executing call and its
shared window is invalidated when that scope changes. Visual tokens occupy
normal context positions; there is no history-wide image-count or
visual-token limit. Resumable GLM and Qwen
prefill preserves main/MTP state per request and masks unfinished device
positions between scheduler ticks so padded decode graphs cannot alter them.

**Rank agreement.** Every scheduler derives lookup, snapshot and eviction
decisions from the same journaled inputs. The warm record supplies rank
0's slot count; each tick carries its previous decision digest. A peer
compares its own digest before applying the next record and exits on a
mismatch. Decisions also appear in the operation stream.

**The NVMe cold tier.** With `nvme_cache` enabled, entries the arena
evicts survive on a preallocated slab per rank (`engine/nvme_tier.hpp`,
`sched/disk_cache.hpp`). A spill copies an entry's blob and the cache
blocks its metadata pins into 4 KiB-aligned records written with direct
I/O, and a restore reads them into fresh pool blocks and an arena slot
before the request attaches. Every byte of the tier's device work is
enqueued by the engine thread on the model stream at a tick's top, two
staging slices at a time, exactly as the arena's own copies interleave
with the decode replays. A file worker moves slices between pinned staging
and the slab and never calls into CUDA. Blocks are shared on disk by
physical identity (the pool's block id and its contents generation), so a
document and its attached variants are stored once, and retention is LRU
within the capacity. The index is scheduler state, identical on every
rank: spills and restores start as decisions, each rank reports a finished
op to rank 0 over the journal's return path, and rank 0 journals the
world's verdict once every rank has reported, ok only when all succeeded.
Every page carries a CRC-32C, and a failed read or write on any rank is
the same cold miss everywhere. The slab persists under a binding of the
binary, the checkpoint, the effective settings and the geometry. The index
file holds the world's bytes and, beside them, this rank's digest of every
entry's page checksums taken at its commit. At open a rank validates each
entry against its checksum table and reads its token ids back, pruning
what fails, and the world adopts the candidate only when every rank
validated the same bytes. The world acquires the slab's exclusive lock before
truncating or sizing it, so a refused duplicate leaves its contents intact.
An op without progress fails after `op_timeout_s`, and a stuck file worker refuses new
restores at once.

**Diagnostics.** Metrics report hits, misses, saved tokens, snapshots,
evictions, pinned blocks and copy times, and the cold tier's pages,
entries, spills, restores and failures. On a miss, the cache can report
the nearest live prefix or a matching entry in its recent-eviction history.
These diagnostics do not affect lookup or eviction. Entries are local to
the process and are not persisted across restarts.

Tests cover cached/cold equality, short continuation chunks, snapshot
ownership, full-arena eviction, and MTP steps that cross a snapshot cut.
The capacity measurements are in [the v1 sign-off](docs/signoff_v1.md).

## 9. MTP transaction model

MTP verifies a pending token and up to three draft tokens per request.
Depth 1 is the default. Greedy verification must produce the same output
and committed state as plain decode; sampled verification must preserve
the target distribution.

1. Verification runs `1 + depth` rows using row-independent arithmetic.
   Stateful kernels save intermediate states needed for rollback.
2. Each rank evaluates the gathered verifier results and computes the same
   accepted count. A candidate-table result that cannot resolve sampling
   triggers an exact-gather fallback.
3. If all rows are accepted, the final state is already in place. After a
   rejection, the model restores state after the accepted prefix and
   rewinds the logical cache position. Positional KV writes beyond it are
   overwritten by later rows and remain invisible to committed queries.
4. The draft block processes the accepted rows and proposes the next
   drafts. Deeper drafts recursively use that block's own output; their
   cache writes remain provisional until the corresponding tokens are
   verified.
5. Cancellation is applied between scheduler ticks. Rank failure ends the
   service; the HTTP layer reports completed tokens and the applicable
   failure event. In-flight speculative work is not published as committed
   output.

### State snapshots and rollback

GLM's KDA recurrence/convolution and DSA tail-ring kernels save state after
each speculative row except the last, which remains in place.
`GlmDiagnosticModel::session_rollback` restores the snapshot after the
accepted rows. DSA latent rows and completed index pools use positional
writes; their visibility follows the rewound position. Verification uses
at most four rows per request (`kSpecRows`), within the row-independent
GEMV path.

Tests force rejection at each depth, including index-pool boundaries,
and compare subsequent state and greedy output with plain execution.
Other model families implement these operations through the same session
interface, using their own recurrent and K/V state layouts.

### GLM draft layer

The draft block (`models/glm/mtp.cpp`) is the checkpoint's layer 45: a plain
pre-norm DSA + MoE block (no mHC) over `eh_proj([enorm(embed(tok_{q+1})) |
hnorm(h_q)])`, where `h_q` is the main stack's pre-final-norm stream mean
kept in a per-position cache, headed by `shared_head.norm` and the shared
lm head. It owns one more DSA pool ordinal and MoE graph slot, runs over the
prompt's rows 0..P-2 at prefill, and afterwards over exactly the rows the
main stack accepted (only accepted tokens ever enter it, so it never rolls
back); its row for hidden position q uses position q (vLLM's convention —
a uniform shift is RoPE-invariant but not kpool-invariant). Depth is 1
because the layer is trained at depth 1 and because the verify's cost is
linear in rows through the MoE (a second row's experts are new DRAM bytes
unless shared with the first; the decode slots run in expert order so
shared experts are L2 hits): measured 39.8 ms for T=2 vs 31.3 for T=1, so
a k-th draft must be accepted well over half the time to pay. Rank 0 does
not broadcast an accepted count: every rank folds the identical
candidate table and computes the identical verdict (`judge_verify`); the
pick's readback check pins the equality.

**The draft depth (2026-09-06).** `engine.mtp_depth` (1–5) makes the
verify 1 + depth rows and the block propose the later drafts by recursion:
after its rows off the verdict (the head at the last accepted row gives
draft 1), it runs one more row per further draft at the position after
its counter — token the previous draft's pick, hidden its own previous
output row copied into the position cache there (the block's `h^1` in
place of the main stack's `h^0`; vLLM's single-module chaining), position
the counter plus the chain index, the counter unmoved. Everything a chain
row writes is positional and provisional: the next step's real rows
overwrite the latent, the pool and the hidden. The one non-positional
write is the block's tail ring — a second chain row can stash over the
slot a still-open pool's member holds — so the ring is copied before the
chain rows and restored after (`chain_ring_copy`, two 2 KB kernel copies).
The verdict, the commit and the rollback are unchanged over T rows; the
sampled verdict decides the rows as a chain (row t tests the draft fed to
row t+1, a stand moves on, a reject ends on the residual, the last row
reached samples plainly) with the same draws the eager `SampledSpeculator`
makes, and a host fallback at row t continues from there — the rows before
it committed on the device, the gathered row decided under the device's
normalizer, a draft that stands re-running the next row eagerly and
testing the next draft on it. The picker holds one slot per draft; the
feed is `[next, draft_1 .. draft_depth]`; the hop snapshot takes the rows
the step committed past the position. Depth 1 is the two-row step
byte for byte. GLM-5.3 uses scalar graphs beyond depth 1. Measured (2026-09-06, one request): 31.5 ms plain, 42–43 at
depth 1, 54–56 at depth 2 — a verify row is its own expert bytes (~10 ms),
the chain row ~2.5 — and the second draft stands 45–65 % of the time
(prose to code), so depth 2 is −4 % on prose and +4 % on code and JSON;
depth 1 stays the default, the transcripts are identical at every depth.

**Prefill rows are state-only (2026-09-19).** The block runs over every
prompt row to fill its caches, and no head runs for those rows: nothing
reads their output, and a chain row's hidden comes from a decode row. What
later drafts read — the block's latent rows, index pools and tail ring —
is a function of the DSA site's input alone, so `mtp_run_rows` stops a
prefill row once `DsaLayer::enqueue_prefill(..., state_only)` has written
them: no selection or attention, no feed-forward site (it ran through the
host-segmented path and was 5 % of a prefill by itself), no folds. Cold
prefill −6 to −7.6 % at 2K–32K with identical first tokens, long-context
transcripts, passes and acceptance; `DGPP_MTP_PREFILL_FULL=1` runs the
whole block as before.

### On-device verification and drafting

The depth-1 GLM graph includes the following operations:

1. Derive speculative row positions from `d_session_pos_` and read
   the token feed produced by the preceding replay.
2. Run the two-row main-model verify with its recorded boundary folds.
3. Gather rank-local pick tables and derive the same verdict on every
   rank. The greedy table contains canonical candidates encoded as
   lossless digits; a digest group checks the preceding verdict's
   readback. Sampling extends the table as described in §10.
4. Commit the accepted rows and restore intermediate state after a
   rejection using `spec_commit`. Advance the session position
   by the committed count.
5. Prepare draft-block rows from the verdict. Unused rows have negative
   positions and do not update cache state. Save the verifier's next
   token before the draft pick reuses the verdict slot.
6. Run the draft block and select its next proposal. Deeper MTP also
   runs chained draft rows through the block.
7. Write the next token feed, preserving state needed for a fallback
   or later host bookkeeping.

`glm_pick_test` checks device kernels against host oracles. The
loopback graph tests compare verdicts, subsequent state and greedy
transcripts with eager speculation. The model's decode-row limit and
graph-family selection determine how many requests share a replay (§11).

### Pipelined replay

The engine can return a step's verdict while the graph's draft tail is
still running. A kernel publishes a replay sequence to pinned memory
after verification, allowing the host to process the verdict and enqueue
the next replay without waiting for that tail.

Scalar and batch variants share persistent device token feeds. Grammar
masks and other host-prepared rows use a staging handshake:
`spec_stage_wait` waits for the host's published sequence, then
`spec_upload_words` reads the staging rows. The wait is bounded and
reports a timeout through pinned status. Publish the staging sequence
before draining a replay that depends on it.

The bus supports two live replay windows with FIFO completion. Each
shape alternates between two graph variants so cells are not reset while
their previous window is in flight. Prefill, graph capture and sampling
fallbacks drain live windows before issuing eager collectives. A fallback
also marks its provisional draft state for replacement before draining.
After the older replay settles, the engine freezes every live slot's
verified drafts before collecting any current verdict. Draining for one
slot's fallback can publish new drafts for the entire batch; those new
drafts must never replace the inputs used to resolve another slot's
current accept/residual decision or update its context. The same snapshot
precedes the drain when pipelining is disabled.

`DGPP_PIPELINE=0` settles each replay immediately after launch;
`DGPP_PIPELINE_TRACE=1` logs launches and settlements. The stats
line's `ms/step` measures the engine call interval, which is
verdict-to-verdict during steady pipelined execution. Compare tokens per
second as well as this interval when evaluating a change.

The verdict uses a kernel-published sequence rather than an external
event-record node. External event records caused replay stalls in
in-process multi-rank tests and are rejected by graph validation. See
[the investigation](docs/batched_mtp_graph_stall.md) for evidence.

### Sampling and draft depth

The graph picker applies each request's penalties, constraints and sampling
settings. GLM's greedy draft is accepted using its probability under the
verifier distribution; a rejection samples the residual distribution.
Qwen also supports sampled proposals, with acceptance based on the ratio
between target and proposal probabilities. Both paths use exact gathered
logits when the candidate table cannot resolve the decision.

A fallback restores provisional draft state, completes the decision on
the host and prepares the next token feed. Tests compare the device path
and fallback against the same sampling oracle, including count tables and
subsequent draft state. Greedy MTP is checked for transcript identity;
sampled runs are checked against the corresponding speculative algorithm.

`engine.mtp_depth` selects 1–5 draft tokens. GLM-5.3 uses scalar graphs
beyond depth 1. Qwen and GLM-4.7 support deeper batched draft chains within
its runtime row limit. Depth 1 remains the default because extra verify
rows read more expert weights, and higher acceptance does not always
offset that cost. See [the MTP guide](docs/mtp.md) and
[benchmarks](docs/benchmarks.md) for configuration and measurements.

The first draft after admission is prepared eagerly after prefill selects
the pending token. Confidence-based selection of verification depth is
not implemented.

## 10. Tokenization, templates, logits, and sampling

### Tokenizer and templates

`src/text/tokenizer.*` implements the supported GLM and Qwen
ByteLevel-BPE configurations. It validates the checkpoint's regex,
normalizer, BPE options and added-token rules at load. GLM uses no
normalizer and `ignore_merges=true`, including a whole-word vocabulary
lookup before merging. Qwen uses NFC normalization and performs the
merge walk. Unicode tables and normalization live under `src/text/`.
Unsupported tokenizer configurations are errors.

The tokenizer is loaded once; encode and decode are const and
thread-safe. BPE merges use adjacent spans into the mapped pretoken. Small
words and geometrically shrinking runs use in-place passes. Long words get
a budget of four times their initial symbol count in pair probes, then
switch at a pass boundary to a heap ordered by rank and input position.
Each heap phase merges only pairs available at its start; newly created
neighbors wait for the next phase, including when their rank is lower.
This preserves the original all-occurrences, left-to-right semantics while
bounding repeated scans. There is no deployment setting for the algorithm.
An optional per-tokenizer cache reuses IDs for mapped words of at most 256
bytes. Its configured slot count is bounded, collisions replace entries,
and try-locks let a busy shard fall back to normal merging. It stores owned
keys and IDs, preserves the GLM vocabulary shortcut, and defaults to disabled.
See [tokenization](docs/tokenization.md) for bounds and validation. Golden corpora compare token IDs and decoded bytes against
reference tokenizers and are keyed by the tokenizer file's hash. A
different checkpoint revision must use its matching corpus.

Template integers use signed 64-bit values. Addition and subtraction reject
unrepresentable results with a line-numbered error. Range and slice iteration
stop when the next value exceeds the integer domain, preserving finite
sequences at its boundaries; out-of-range list indexes yield undefined.
Replacing an empty pattern inserts at each UTF-8 codepoint boundary,
including both ends, with a checked result size before allocation.

`src/text/chat_template.*` parses the checkpoint's Jinja template at
model load and renders its syntax tree per request. It implements the
supported statements and expressions with transformers-compatible
whitespace, truthiness and JSON rendering. Unsupported constructs fail
during parsing; rendering errors identify the template line. Rendering
state is per call, so the parsed template can be shared. Golden tests
cover rendered bytes and encoded IDs for text, reasoning and tool calls
in each supported family.

Compilation limits source size, expression tokens and recursive parser entries.
Each render limits evaluator/macro depth and interpreter dispatch steps. Macro
buffers and block captures share a cumulative emitted-byte counter; output,
concatenation and replacement builders check result size before growth. Range
cardinality is checked before allocation. The defaults are documented in
`src/text/chat_template.hpp`; exhaustion uses the existing line-numbered error
path. These selective guards do not bound all helper work, implicit value copies,
collections, allocations or elapsed time. Shared-object cycles and a broader
allocation policy remain separate work.

The Python golden generator uses Jinja's `ImmutableSandboxedEnvironment`.
The sandbox blocks private-attribute access and mutation of built-in input
collections; namespace assignments, loop controls and the JSON filter
retain their reference semantics. This restricts template capabilities, not
CPU or memory consumption, so untrusted templates still require resource
isolation when generating reference data.

### Sampling semantics

The model exposes FP32 logits for its vocabulary slice. Greedy selection
merges local maxima in canonical order: descending logit, then ascending
token ID. Stochastic selection uses the same ordering in the host and
device implementations.

Sampling applies repetition, frequency and presence penalties, logit bias
and the constraint mask before selection. Temperature scaling is followed
by top-k, min-p and top-p; the token crossing the top-p threshold remains
in the set. The selector walks FP32 probabilities with an FP64 cumulative
sum. A counter-based SplitMix64 RNG derives draws from the request's
seed and counter. Greedy selection consumes no random draw.

Defaults come from `generation_config.json`, with explicit handling of
missing fields and EOS IDs. Deployment penalty defaults, process flags and
request fields override them in that order; omitted or null request fields
inherit the served defaults. Generation stop IDs are resolved separately from the model's
`config.json` EOS: Qwen PLE uses the trained EOS for n-gram padding and
context resets. `/v1/models` reports effective defaults. The service journals
sampling parameters as float bits together with the seed, allowing peers
to reproduce the request's draws. Eager and graph engines both support
sampling; a backend without that capability rejects stochastic requests.

The full host sampler, eager greedy reports and bus sampling fold skip
context counting and penalty application when the effective repetition
penalty is 1 and both additive penalties are positive zero. Active and
negative-zero parameters retain the original arithmetic; reference samplers
remain unchanged. The numerical contract is non-NaN logits, round-to-nearest
and gradual underflow, without preserving floating-point exception flags or
traps. Greedy requests carrying penalties journal their sampling parameters
even when they do not request probability reports.

### Candidate tables and exact fallback

Each rank supplies its local top candidates and a slice log-sum-exp.
Merging the sorted lists produces the exact global prefix; folding slice
normalizers in rank order accounts for vocabulary entries outside it.
`sample_from_prefix` resolves only when that prefix contains enough
information for the request:

- Finite top-k needs the complete requested support.
- Min-p needs the cutoff, and top-p needs the nucleus crossing.
- Unrestricted temperature sampling resolves when the draw falls within
  the prefix's probability mass.

A fallback leaves the reserved draw unchanged. `bus_gather_logits`
then transports each rank's penalized FP32 slice to every rank, and
`sample_complete_logits` completes the same decision under the
already-folded normalizer. Exact prefixes widen through 1,024, 8,192 and
65,536 candidates before a full sort if needed. A complete-list fallback
must use the same sharded normalizer; substituting a differently rounded
denominator can change a threshold decision.

Candidate and normalizer fields use lossless digit encodings in BF16
collective buffers. Full-logit gathering uses four 8-bit digits per FP32
value, or eight wire bytes per vocabulary ID. Each slot has one nonzero
contributor, so summation preserves the digits, including the original
NaN payloads, signed zero and subnormal bits. A decision digest checks
that ranks interpreted the gathered data identically.

`engine.sampling_candidates` defaults to 128 per rank and accepts
1–256. The graph picker also accounts for the configured row count and
available latency-slot space. Narrower tables can increase fallback
frequency without changing the sampling distribution.

### Device execution

`src/kernels/sample_pick.*` prepares penalized logits, computes slice
normalizers, selects local candidates, merges rank tables and evaluates
the verdict. Each row retains scalar arithmetic. Normalization uses fixed
256-element chunks and pairwise trees; `common/det_math.hpp` supplies
host/device-matching exponential and logarithm functions. Explicit FMA
operations and compiler contraction settings keep the numerical contract
consistent across implementations.

The local selector uses a composite logit/ID key. A bound from per-thread
maxima narrows the candidate list; exact radix and tie-handling paths
cover lists too large for the small sort. The verdict merges canonical
prefixes, folds normalizers in rank order and applies the shared selector.
Tests compare candidates, normalizers, tokens, logprobs, counters and
digests against the host oracle, including flat distributions and ties.

Each request slot holds sampling parameters, a counter RNG and a token
count table. A speculative row sees the committed context plus the
appropriate fed tokens. The commit updates counts for accepted rows.
On fallback, the adapter gathers the saved verifier logits, completes
sampling on the host and replaces the provisional feed and draft state.
Verifier logits are saved before the draft head reuses their buffer.
Fallback decisions use the replay's actual verification width: its last
row is a plain sample, and block verification consumes one uniform per
draft verified in that replay. The configured maximum width still sets
the scalar snapshot stride and the number of drafts prepared for the
next step.
The sampled-MTP oracle gates follow scheduler token and retirement events,
compare every live transcript through its final token, and cover grouped
admission, staggered arrival and reused slots. Stored request results are
populated at retirement and cannot be used as live transcripts.

### Logprobs and validation

At positive temperature, logprobs describe the final filtered and
renormalized sampling distribution. At temperature zero they describe
the raw distribution used by the greedy reporting path. Chat requests
can ask for `logprobs` and up to 20 `top_logprobs`; the legacy
route uses its integer logprobs field. These reports cover generated tokens;
prompt scoring is not implemented. Both routes reject non-null
`prompt_logprobs` explicitly, while null is treated as omission.
Each returned token carries its corresponding report through scheduler
events and the HTTP response.

The common greedy path avoids the full sampling calculation. Greedy
requests needing penalties or logprobs use the reporting path while
retaining canonical argmax selection. Eager/graph and host/device tests
compare both results and reports.

`scripts/fabric_sampling_profile.py` evaluates candidate mass on
teacher-forced texts; `scripts/serve_width_sweep.sh` measures fallback
cost on served workloads. Diagnostic gathers are excluded from throughput
measurements. See [numerics](docs/numerics.md) for the procedure and
[benchmarks](docs/benchmarks.md) for dated results.

### Constrained tool calls

Tool rendering keeps `name`, `description`, `parameters` and `strict` in
wrapped or flat definitions, preserving member order and nested schemas.
DeepSeek namespace metadata is retained so prompt names agree with the
decoding grammar. Other tool metadata is omitted from prompts unless the
server runs with `DGPP_TOOLS_RAW=1`.

`src/text/tool_grammar.*` implements the tool-call formats used by the
supported templates. A per-request grammar supplies the allowed token
mask for each position. `tool_choice` controls whether calls are
optional, required, forbidden or restricted to a named function;
`parallel_tool_calls: false` limits the turn to one call. The grammar
also applies in auto mode to validate calls the model chooses to make.

Names and keys are matched through token text, allowing different BPE
segmentations of the same valid string. Schemas determine argument types,
and the keys close to the properties a schema declares: JSON Schema's
`additionalProperties` default is open, but that is a validation semantic,
and as a decoding grammar an open key slot is free text the model fills
from its own prior — an undeclared name, or the same one twice, which a
client cannot tell from a model fault. A schema that declares no
`properties` at all has nothing to close to and keeps the free key; an
explicit `additionalProperties: true` keeps it as well, and is noted once
naming the tool.
An explicitly empty `properties: {}` closes to the empty key set. A
schema-valued `additionalProperties` also closes the declared top-level set
in non-strict mode; it cannot type arbitrary argument names on this path.
Strict schemas still reject unsupported forms. This policy applies only
to top-level tool arguments: nested objects and `response_format: json_schema`
retain the JSON machine's ordinary open default. With free argument keys,
MiMo's compact XML grammar rejects repeated names, including undeclared
names and delimiters merged into a token. Tokens that decode to no text
preserve the current grammar state. Other tool formats can repeat a free
key; the parser rejects that block as literal content, so `required` and
named tool choices are best-effort on those paths.
`grammar_tool_from_function`
builds the constraint. With `function.strict: true`, unsupported
schema keywords are rejected by path. In non-strict tools, supported
types remain enforced while unsupported value restrictions are logged
and left unenforced. Integer bounds are supported; arbitrary numeric
bounds, string patterns and formats are not all enforceable.

A masked token is absent from the sampling distribution: it has zero
mass, is excluded from top-k and cannot be selected by a rounding guard.
An entirely masked vocabulary slice contributes no normalizer mass.
Host and device samplers use the count of allowed IDs and renormalize
over that set. A masked draft is always rejected.

Grammar state belongs to each request slot and advances only with
committed tokens. Each rank reconstructs it from the journal's grammar
specification and the same tokenizer. For MTP verification, each row's
mask reflects the corresponding tentative prefix; it is used only if
the preceding draft was accepted. Draft generation itself remains
unconstrained. The prefill pick is the first constrained position.

A batch stages its mask rows by batch position and a lone request by
slot, and a request's position need not be its slot. Every replay
therefore stages the rows it reads for each of its requests. A request
without a grammar writes zero headers into its rows, so a mask never
outlives the request that staged it.

The graph saves verifier logits after penalties and masking, before the
draft head reuses the buffer. Exact-gather fallback reads that snapshot
and checks its covered mass against the device result. Tests compare
host/device masks, sampled outcomes, constrained eager/graph execution,
and tool-call goldens over each real tokenizer.

### JSON output

`src/text/json_grammar.*` implements `response_format`:
`json_object` requires one complete JSON object; `json_schema`
requires a JSON value conforming to the supported schema. JSON output
can be combined with tools: under `tool_choice: auto`, the first value or
tool opener selects either a schema-conforming answer or a tool-call turn.
`none` forces the JSON answer; `required` and a named choice still require
tool calls. Reasoning can precede either branch, but EOS is withheld until
the answer or required call is complete. The combined mode and schema
travel through the admission journal to every rank.

The implementation has three layers:

1. `JsonLexer` tracks RFC 8259 syntax: containers, strings and escapes,
   numbers and literals. Structural whitespace is limited to 16 consecutive
   bytes so constrained generation cannot spend its whole budget on
   whitespace. Whitespace inside a string does not count toward that limit.
2. `compile_json_schema` validates and compiles supported keywords:
   types and type lists, properties, required keys, additional properties,
   item schemas and counts, scalar enums and constants, `anyOf`, and
   numeric bounds. Unsupported keywords report their schema path.
3. `JsonMachine` combines lexical state with schema cursors. It filters
   value types, constrains keys and enum values, checks required members
   and array sizes, and keeps alternatives for `anyOf` until input
   disambiguates them. A value is complete when an applicable cursor accepts.

Integer-only schemas admit neither fractions nor exponents. Bounds are
normalized to an inclusive int64 range, rounding fractional limits inward
and adjusting exclusive limits. For a magnitude prefix M, possible
completions lie in intervals `[M * 10^k, (M + 1) * 10^k - 1]`.
The cursor rejects a digit when no completion can satisfy its signed
range and checks the final value again at termination. Bounds combined
with enums filter the enum members during compilation.

General `number` bounds retain decimal significant digits and exponents.
Before an exponent opens, a mantissa prefix describes an interval at each
decimal scale; after it opens, the fixed mantissa determines a range of
allowed integer exponents. A prefix is admitted only if some continuation
can satisfy the bounds, and termination checks the complete value. Decimal
comparison avoids rounding an out-of-range generated value onto a boundary.
Bounds use the schema DOM's numeric values (int64 or double, serialized in
shortest round-trip form). Inclusive and exclusive bounds apply equally to
response schemas and tool arguments; nonnumeric alternatives are unaffected.
Tool-call parsing preserves the original JSON when reserializing through
the numeric DOM would round a value or exceed its range, so normalization
cannot move a constrained argument across its boundary.

`JsonTables` precomputes lexical token behavior and groups tokens with
the same structural prefixes and tails. Mask construction can then test
representatives, with individual simulation for stack-dependent or
schema-constrained text. Bounded-integer positions also recheck numeric
tokens against prefix arithmetic. Tests compare the optimized mask with
simulating every token, using random walks through each supported schema
shape; completed walks must parse and conform.

The service compiles schemas on rank 0 and journals the specification.
Strict unsupported schemas receive a 400 error naming
`response_format.json_schema.schema.<path>`. Non-strict unsupported
schemas fall back to JSON-object mode with a warning. Each peer builds
the same machine from the journal and its tokenizer.

## 11. Runtime and API

Research inference uses a separate, opt-in tool path. The host-only GLM-5.3
target catalog maps capture IDs to checkpoint modules, full weight
shapes, and each rank's input-column interval. `dgpp-research-inspect` requires
`engine.research_tools=true` and advertises only target discovery. It does
not attach to the serving process or initialize a model. The separately gated
`dgpp-research-worker` owns a resident model partition and an inherited Unix socket
for bounded baseline logits, greedy generation, and last-token capture. Its
research model walk is a distinct template instantiation; the ordinary walk
does not compile capture branches or copies. Capture reads the shared expert's
BF16 input and FP32 down accumulator before routed accumulation. Worlds 2 and 4
reuse the rank journal for settings/build agreement, commands and bounded
capture replies; tensor parallel inference uses the existing CollectiveBus.
The head assembles full-vocabulary logits and capture columns, verifies
replicated tensors and sums shared FP32 outputs. The research launcher stages
identical binaries and cleans only its recorded processes; owner/peer failure
aborts the world. Protocol v2 adds bounded global weight reads, teacher-forced
likelihoods, and candidate epochs. Adapter manifests bind exact checkpoint,
quantization, tokenizer and factor hashes. Staging, activation and reset use
all-rank barriers; no partially installed candidate can be evaluated.

`engine.runtime_adapters` independently gates the low-rank execution path in
research and ordinary serving. A is partitioned by input columns, B is
replicated, and FP32 rank-space values are gathered losslessly and summed in
rank order before a single BF16 boundary addition. Zero factors skip that
addition. The ordinary disabled walk has no adapter kernels, scratch or
collectives. Serving uses the existing request slots (1–16). The separate
fitting worker processes one evaluation request at a time. Attention factors
consume each span's DSA input before its scratch is reused, retaining
rank-space rows in walk order;
MLP factors follow the existing kernel groups. Adapter installation requires
every session to be idle. Graph serving packs each rank's FP32 partials into
disjoint numeric byte-digit slices and records the existing BF16 collectives;
GPU reconstruction sums the original FP32 values in rank order. The adapter's
scratch is separate from the model's recorded boundary buffer. Only an enabled
adapter increases the bus's graph-node allocation, sized from its projection
count and ranks; the serving memory plan includes those additional records.
The normal graph budget and allocation remain unchanged. MTP proposals
are verified by the adapted main model, and prefix snapshots retain that
model's state. Worlds 1/2/4 support the shipped Mixed346 template's graph/MTP
execution, FP8 KV, BF12 weights, vocabulary embeddings and prefix caching.
Serving checks artifact identity during
its settings handshake and includes it in the configuration digest; the
launcher stages only the manifest and factor file. By default, each serving rank
hashes the checkpoint metadata and sidecars, checks the revision and weight file names/sizes,
and validates adapter factors and geometry without reading base weight contents.
`engine.runtime_adapter_verify_weights` explicitly enables full base-weight
hashing with per-shard progress logs. Only full inspection produces an exportable
checkpoint fingerprint; research workers retain that path. Metadata inspection
cannot detect same-sized weight-content changes. Both modes check file sizes
and modification times again before installation. See
[runtime adapters and research inference](docs/runtime-adapters.md) for the
contract and usage, and the [worker protocol](docs/research-inference.md#protocol-version-2)
for framing and operations.

The shared JSON parser validates number grammar before conversion, retaining exact
signed integers when representable and the existing double fallback otherwise.
Its prefix-parsing API remains available; `parse_document` additionally requires
only JSON whitespace after the root. Completion bodies use document parsing,
including before file-input normalization, as do string-encoded function arguments
in request history. Malformed bodies receive HTTP 400 naming `body`; malformed
embedded arguments name their history field. This does not change the separate
model-output parser's precision-preserving fallback.

HTTP request lengths are fully parsed as unsigned decimal integers after trimming
space/tab padding. Repeated `Content-Length` fields must agree numerically and
become one canonical field; comma-separated lengths are rejected. Invalid or
conflicting lengths receive HTTP 400 and close before handler dispatch. Exceptions
escaping `HttpHandler::handle` retain their diagnostic in server logs and return a
generic HTTP 500 JSON error. Service-level error responses are unchanged.
Parser refusals stop further request processing and drain queued responses before
closing, including earlier pipelined replies under output backpressure. Handler
exceptions replace only that handler's pending output, preserving earlier replies.
Input arriving during the drain is discarded without dispatch or buffering so
unread request bytes do not reset the socket when queued output finishes.

The server separates HTTP processing from model execution. Rank 0 runs
the text frontend and generation service; every rank runs a scheduler and
model engine. The HTTP thread owns connections and publishes prepared
requests. A persistent preparation pool has one worker per configured engine
request slot. Workers parse and validate JSON, render templates, tokenize
prompts and prepare images. Completed requests enter admission in completion
order; request identities and arrival timestamps survive file extraction and
preparation. File extraction uses its separately bounded workers so subprocess
waits do not occupy preparation threads. The engine thread owns scheduler
admission, model operations and token events. Sockets are written only by HTTP.

The preparation queue admits at most `engine.max_concurrency + engine.queue_limit`
requests across queued, running and completed stages. A 1 GiB budget bounds
retained input and prepared payloads, including per-choice token/image copies
and a conservative allowance for metadata and grammar strings. Reservations
stay charged through scheduler admission and response completion. Temporary
parser and frontend allocations are additional; the request limits and fixed
worker count bound their concurrency. Unstarted disconnected requests release
their capacity immediately. Workers sleep on a condition variable when idle
and join before the service's frontend dependencies are destroyed.

Explicit and fixed sampling seeds retain their meaning. Seedless requests draw
once on HTTP when their prepared result reaches admission; completion order can
therefore change their random draws. Preparation wait and work histograms expose
the new stage, and request latency begins at HTTP dispatch, before preparation.

The HTTP loop drains asynchronous output once per pass. `http.stream_flush`
defaults to `pass`, which retains the 25 ms quiet-loop timeout for generated
output. Preparation and file completions always notify through a nonblocking,
close-on-exec `eventfd`; `wake` also notifies for generated output.
Producers publish results under their existing
synchronization, then notify; the HTTP thread clears the accumulated counter
and performs its normal drain and socket flush. Notifications arriving during
a drain remain pending for the next pass. The timeout still drives maintenance
when no output is available.

A copyable notification handle owns the descriptor independently of the server,
so a late file worker cannot write a recycled descriptor after server teardown.
File workers publish a value or exception through a separate promise before
notifying: the worker's `std::async` future alone becomes ready too late to
notify from inside that worker. Workers remain joined during service teardown.
Token text and logprobs may be delivered separately; wake mode also drains
legacy logprob-only updates. Rejections, retirements, shutdown and engine
failure notify without changing scheduler or journal decisions.

Streaming keep-alives run in `GenerationService::idle()` after draining all
normal and terminal events. `HttpResponseWriter` frames comments inside HTTP
chunks and owns a monotonic silence clock per connection, shared by every
choice of a request. Stream start, queued events/comments and successful
socket writes refresh that clock. Pending output suppresses pings so a slow
reader does not accumulate redundant comments. The default interval is 30
seconds; cluster `http.sse_ping_interval`, CLI `--sse-ping-interval`, then
request `sse_ping_interval` override it in that order. `-1` disables pings.
Queued and prefilling records remain visible to this HTTP pass even while
the engine thread is busy. Pings never touch token counters, scheduler state,
journal records or watchdog progress, and stop at stream termination.

### Scheduler

`src/sched/scheduler.*` depends on `SchedulerEngine`, which exposes
prefill, reservation, decode, close and cache operations without exposing
logits. The engine includes token selection in each model operation;
on the fabric, those picks and model reductions are collectives.

Each tick performs bounded prefill work, then decodes the next canonical
slice of active requests. Admission chooses
the oldest request that fits the free pool and an available slot, allowing
smaller requests to pass a blocked larger one. A sustained stream of small
requests can therefore delay a large request.

With a positive prefill budget, non-group-advance engines divide the tick's
budget into equal aligned shares among unfinished prefills. While a prefill
is in flight, at most one oldest-fitting request needing chunked prefill joins
those shares. Early admission admits queued text regardless of total prompt or
cached suffix length. Eager and graph serving enable it with automatic budgets
on every serving family and share prefill work with decoder verification.
`engine.prefill_early_admission` overrides the default. It needs
a free slot, an aligned share and its existing full reservation; this scan
does not evict cached entries to make it fit. Short text therefore need not
wait for leftover budget behind a long prefill when early admission is enabled.
In that mode, a short suffix takes only
its aligned tail; unused whole chunks from its share are divided among
unfinished readers before their advances. Sub-alignment tails and the
original align-down leftover keep their existing treatment. A lone reader,
or readers that all fit their original shares, keep those shares: changing
the budget without a recipient can introduce extra global-grid cuts.
Qwen's resumable cursor spends its cap from its current position and retains
structural/snapshot cuts, without redundant automatic model-grid cuts.
Other families retain their existing grid contracts. Required cuts can still
end an advance before it uses the entire cap.
If the busy budget cannot cover all readers, the
existing rotation gives them bounded turns.

This changes admission during an unfinished non-group prefill, not image or
group-advance eligibility, nor admission when no prefill is in flight.
Earlier text decoding can switch later ticks from the idle to the busy
budget and delay the long prompt's completion; token caps are not wall-time
latency guarantees. Skip-fit admission still does not guarantee progress
for a request that never has enough free KV capacity.

With [shared reads](docs/prefix-cache.md#openings-read-once), a queued text
request can wait for a compatible head snapshot. The scheduler compares
tokens through the aligned opening, including the next token when draft
prefill uses lookahead. A running reader must hold a snapshot slot. For
readers starting together, the scheduler counts free and evictable slots
after protecting planned attaches and accounting for earlier snapshot claims.

Admission and adaptive budgeting consider the queue in order. Each waiter
keeps a free request slot and contributes no reader share or arrival while
waiting. The slot remains available to it when the wait ends, even if a
larger budget now fits its whole prompt. KV blocks remain subject to the
usual fit check. The wait ends on publication, cancellation or a missed
snapshot. It also ends at the first admission decision where computed
prompt tokens since the start of the first shared pass reach the aligned
opening length times the request slot count. Every rank receives the same
setting and uses the same token count.

An unfinished prefill holds its slot, KV reservation and private
snapshot until completion or cancellation; its device positions are hidden
between chunks so padded decode graphs cannot mutate its state. The optional
idle budget permits larger chunks when no request is actively decoding,
checked after the cancellation sweep at each quantum. Both budgets ride the
settings and warm journal records. The cursor retains mandatory model and
snapshot cuts separately from the current budget grid, allowing later chunks
to grow without skipping a snapshot. Zero budgets retain full-prompt admission.

EOS, cancellation and token limits are applied to each returned token,
including the prefill pick. A multi-token result can retire a request
before all returned tokens are emitted; the unused suffix is discarded.
The engine and cache handle the corresponding state boundary. Slots are
reused after retirement. Tests compare independent and concurrent runs,
including cancellations, batching and reuse.

Scheduler decisions depend only on journaled inputs and deterministic
resource accounting. Wall clocks, thread arrival order and unordered
iteration must not influence collective order.

### Text API

Completion response `timings` are a separate compatibility view over the
service's request timestamps and token counts. Their prompt rates exclude
cached tokens and initial admission queue time; decode rates exclude prefill
picks. The view preserves the existing usage, scheduler meters, Prometheus
histograms and throughput logs. Final stream events carry timings even when
usage is disabled; see the
[response contract](docs/openai-compatibility.md#completion-timings-dgpp-extension).

`src/serve/generation_service.*` and `http_server.*` implement:

| route | behavior |
|---|---|
| `POST /v1/chat/completions` | Chat templates, streaming or one-shot responses, sampling, tools, supported structured output, stop strings and multiple choices |
| `POST /v1/completions` | Legacy string-prompt completion; its accepted fields are a subset of the chat route |
| `GET /v1/models`, `GET /v1/models/{id}` | Served model information |
| `GET /health` | Liveness probe |
| `GET /metrics`, `GET /v1/metrics` | JSON scheduler and service counters, including cumulative MTP verification counters under `scheduler.spec_decode` (after exact fallback resolution); both paths return the same format |

The scheduler snapshot includes `decode_batch`: engine-local graph launch totals,
verification and padded row totals, a capacity histogram, and the last launched
batch shape retained while idle. Accounting occurs after successful graph launch
and adds no device work or journal operations; see [operations](docs/operations.md#decode-graph-batch-counters).

Chat messages support system, user, assistant and tool roles. The text
frontend handles the checkpoint's template, reasoning markers and tool
format. Unsupported input modalities and request fields are rejected
with errors naming the parameter. Supported schema constraints and
tool-choice rules are enforced through token masks as described in §10.

DeepSeek-V4.1-Flash-1214's frontend emits the control tokens for turns,
reasoning and tool calls directly. It tokenizes the text between them with
added-token matching disabled, so a quoted marker stays literal. Assistant
history can also contain the checkpoint's eight grounding markers. The
[1214 encoder](docs/model_cards/DeepSeek-V4.1-Flash-1214.md#chat-encoding)
has a distinct prefix cache key. Earlier V4.1 releases tokenize the entire
rendered prompt.

Before rendering, assistant `thinking` content parts are folded into owned
`reasoning_content` storage unless an explicit string already supplies it.
Null reasoning is treated as absent. Redacted thinking and signatures are
dropped; thinking-only content becomes an empty string. This normalization
also applies to assistant tool-call history. Other roles and content parts
retain their existing validation; the checkpoint template controls which
history reasoning is rendered.

Sampling defaults come from `generation_config.json`, with configured
and per-request overrides. Parameters include temperature, top-p, top-k,
min-p, repetition/presence/frequency penalties, seed and logit bias.
Logprobs use the sampler's distribution; temperature zero reports the raw
distribution. A backend without the needed sampling or mask capability
rejects those requests.

Streaming responses begin with the role, emit content/reasoning/tool
deltas, then finish metadata and `[DONE]`. Each choice's preamble waits
until its first output chunk, or its terminal chunk when the completion is
empty. The legacy route delays its initial empty text chunk the same way.
HTTP headers and keep-alive comments can arrive before generation completes.
Incomplete UTF-8 tails are
held until a complete sequence can be written. Stop-string matching holds
a possible match suffix back from the client and journals retirement when
a stop is found. Multiple chat choices use separate scheduler requests
and can share a prompt through the prefix cache.

### Image inputs

`ModelFrontend::prepare_chat` returns prompt tokens and optional owned RGB
images with token spans. `supports_images` on both the frontend and engine
controls admission and the model endpoint's `input_modalities` field.
GLM's frontend decodes PNG/JPEG data URIs, applies bounded resize/padding and
expands image markers before running the checkpoint's normal chat template.

The GLM encoder loads the replicated BF16 `model.visual.*` tensors, validates
shapes, and includes their digest in the startup agreement. It runs patch
projection, 24 noncausal vision blocks with axial RoPE, spatial downsampling
and the merger. Startup memory planning includes its weights and maximum
workspace; all CUDA buffers are allocated before ranks begin collectives.
The arithmetic target is CUDA BF16 eager attention: FP32 RMS reductions,
unfused FP32 rotary products, BF16 QK/scaling boundaries and FP32 softmax.
All vision projections select FP32 reductions and BF16 output, with a fused
epilogue for bias. Final LayerNorm uses the CUDA reference’s Welford reduction
order. Attention
batches heads with values stored as `[heads, tokens, head_dim]`; query tiles
reuse the algorithm selected for the untiled matrix to avoid changing its
reduction order. Tiling stays within the reserved workspace. The independent
oracle gates full-depth relative RMS at 0.5% and cosine at 0.99998.

Image embeddings replace their placeholder rows in all four mHC streams
during prefill. The MTP prompt pass applies its embedding norm to the same
features at its shifted token positions. This handles image spans across
language-model prefill chunks. Eager and graph adapters share normal slot
opening and sampling; decode graphs consume ordinary generated token IDs.
Image admissions run individually and support prefix-cache lookup and
insertion. The GLM and Qwen graph engines support resumable image prefill with a
configured token budget; image requests do not use grouped prefill.

### Admission journal

`src/serve/fabric_serve.*` sends newline-framed JSON from rank 0 to
peers. A settings record supplies the model, version and shared engine
configuration before construction. The warm record checks effective
configuration and cache capacity and coordinates startup graph capture.
Each subsequent tick record carries accepted submissions and
cancellations, plus digests of the previous tick's operation stream and
prefix decisions. Peers apply the record before executing that tick.
Image submissions also carry bounded base64 RGB bytes, dimensions and prompt
spans. Decoding and resize happen once on rank 0; every rank validates the
journaled geometry and runs the same encoder input.

Only accepted scheduler changes are journaled. HTTP validation failures
stay on rank 0; token production and retirements are derived by each
scheduler. A peer rejecting an admitted request or deriving a different
digest exits with an error. The stop record is handled between ticks.
The NVMe cold tier adds the journal's one return path: a peer writes a
status line for each cold tier op its worker finishes; rank 0 reads those
lines between passes, and the tick record's `dk` field carries the world's
verdict on every op all ranks have reported, applied before that tick.

### Eager and graph engines

`src/engine/eager_engine.hpp` wraps model calls and pick callbacks.
`src/engine/graph_engine.hpp` records scalar graphs per request slot
and a family of batched variants. Both adapters use `PrefillTask` to own
yielded prompt, image and snapshot data. `PrefillContinuation` tracks cuts
and progress, `PrefillBatch` plans mixed rows and commits reader state, and
`RowRun` describes the layer walk. `SessionModel` supplies the common session
implementation; legacy GLM shares these helpers through its existing facade.
The executor owns architecture-specific attention, recurrence and projections.
`RowRun::for_each_kernel_group` keeps the decoder prefix separate and groups
compatible reader spans. Each operation supplies its compatibility rule, so
short cached tails retain their projection arithmetic while expert work can
still share a batch.

The graph engine starts batching at `graph_batch_min_live`, defaulting to
`min(2, max_concurrency)`. `engine.compact_batches` defaults to true and is
journaled before graph construction. Native fixed-depth execution uses the
shared `GraphBatchMapping` to select the smallest compatible bucket by live
count while keeping KV/recurrent state in its original physical slots.
Qwen's numerical dispatch contract retains widths of at most sixteen
verification rows and permits larger widths to shrink within the 17–32-row
or above-32-row range. Other executors retain their capacity constraints.
If no physical family fits, scalar fallback remains available.
Each captured parity has a separate pinned map, uploaded at
replay entry; tokens are gathered to compact rows and the verdict, draft
feeds, sampling state and cache-hop snapshots map back to physical slots.
The host can stage the next map while the previous replay finishes. Block
drafters and confidence-scheduled depth retain physical-prefix selection,
where sparse occupancy can require a wider batch. Closed/padded groups
use inactive positions; compact padding also has request ID -1.

The application allows sixteen request slots. Qwen supports up to 64 batched
decode rows, including sixteen requests at MTP depth 3. Its batch families
cover 2/3/4/6/8/12/16 slot prefixes when the row budget permits. MTP uses
`1 + depth` rows per request. Other model families retain their own row caps.
Qwen's 17-64-token decode walks use kernel-only GEMV chunks for BF16 products,
including BF16 sites retained with FP8 dense weights. Its wide MTP embedding
projection uses MMA above 32 rows. Unsupported kernel shapes fail explicitly;
none of these paths silently falls back to cuBLASLt. Walks of at most 16
tokens and prefill retain their existing dispatch, including MTP hidden
projections that expand each token into multiple matrix rows. C16/MTP3 does not
support scheduled verification: two depth options would need 92 graph variants,
exceeding the bus limit of 64. Capacity validation rejects `engine.mtp_schedule`
before allocating its confidence state. Each graph
variant owns its bus generation cells and parity-specific buffers so a
shape switch preserves collective ordering.

Single-node graph mode uses resident weights and identity collectives.
Single-node mode without graphs uses the eager streaming path. Multi-rank
serving uses resident weights in either engine. Startup memory planning
checks the selected model, context, slots and cache arenas before loading.

Performance depends on model, occupancy, context and MTP acceptance.
Use [the benchmark tables](docs/benchmarks.md) for measured comparisons;
the graph and session tests check numerical behavior across these shapes.

The load clients retain transcript comparison diagnostics separately from
throughput phases in JSON reports, including on a comparison failure.
The exact text and token-count check remains a failure gate.

### Shutdown, admission and failure handling

**Shutdown.** A signal sets a flag that the engine loop reads at a pass
boundary. `begin_shutdown()` rejects new requests, sheds the queue and
marks live requests for cancellation. The next pass journals those
cancellations before broadcasting the stop record. Interrupted streams
receive their completed tokens, a `server_shutdown` event and
`[DONE]`; interrupted one-shot requests receive 503. The HTTP server
drains its responses before stopping. Peers follow the journal to the
stop record, so bus teardown occurs between collective operations.

**Admission.** The default `full` policy reserves the prompt and maximum
completion at admission. The optional `grow` policy reserves the prompt
plus a completion window, then extends the reservation before decoding.
Growth uses transactional block allocation outside graph replay. If the
pool is exhausted, the scheduler ends the youngest request with a length
finish reason. Preemption with later recomputation is not implemented.

**Constrained output.** Tool calls, reasoning output, `response_format`
and supported typed arguments use the text frontend and decoding grammars
described in §10. Unsupported fields and schema constraints are rejected
by name where required; validation tests cover the accepted API behavior.

**Rank failure.** Journal socket closure detects a rank process exiting.
Rank 0 fails active streams with `engine_failure` and exits with status
2; a peer interrupted inside a tick exits with status 3. Silent node loss
relies on the bus watchdog. There is no mid-run failover or automatic
request recovery. The launcher can restart the configured world from its
resident images; clients must resubmit requests.

**Engine progress.** Rank 0's independent watchdog observes scheduler passes,
completed prefill token positions and successful multi-rank collective
completions through atomics. This includes progress inside a model chunk,
before its token count advances. Eager, bulk, stream and graph collectives
publish completions; submissions, polling and failures do not. An active
pass with no observed progress for 120 seconds exits with status 2 without
engine teardown, closing the journal so peers follow the failure path.
The watchdog takes no bus, metrics or logging locks and calls no CUDA APIs.
Idle serving and startup/model construction are outside this deadline.

**Drift detection.** Each tick record contains rank 0's operation-stream
fold (`od`) and, with prefix caching, the cache-decision digest (`pd`).
Peers compare these against their state from the preceding tick. A
mismatch identifies the tick and ends the peer, causing rank 0 to fail the
service. Shutdown hashes provide a final comparison of the full streams.
See [operations](docs/operations.md) for failure drills and log collection.

## 12. Correctness and performance gates

Every model milestone has three tiers:

1. geometry/state tests: shapes, dtypes, ownership, pool boundaries, and
   transactional rollback;
2. numerical tests: layer dumps, logits, top-k indices, and end-to-end greedy
   transcripts against a pinned reference revision;
3. performance tests: kernel time, effective bytes/s, collective time, and
   critical-rank routing measured separately.

Numerical tests must include at least one **hand-computed expectation** for
every spec-critical output. Differential (implementation-vs-implementation)
tests verify consistency, not direction: an inverted selection ordering
passed every bitwise parity test in both directions because the host oracle
and the kernels were wrong together, and only a test with hand-computed
expected logits exposed it.

Device-vs-oracle divergences at selection boundaries are **certified, not
tolerated**: the audit re-derives the spec selection from the device's own
inputs (bitwise, tensor-core dots included) and measures the boundary gap
against the row's actual cross-implementation noise. This discipline caught
two reference bugs that plain tolerance would have absorbed into "FP noise"
— an out-of-bounds tail-seed read for decode batches shorter than kpool and
a gate-indexing typo — while the device path was correct both times. The
reference-dump parity runner carries the same audit for its corpora: a
flipped row is certified from the device's probes AND the dump's own
recorded tensors before it can pass. That guard earned its keep on the
first real-checkpoint run: the dump tool's torch backend paired decoded
q_fp8 with raw uint8 index_k bytes, and because e4m3 is monotone in the raw
byte within each sign class, the corrupted logits preserved near-correct
rankings — the failure was a single boundary swap that the structural
budget happily absorbed while the engine was right and the reference was
wrong. A near-miss bug that survives a tolerance is still a bug; only a
certification path can reject it. Layered the other way: a tolerance kept
as a fallback for rows the audit lacks inputs for must never veto a
certification — a certified near tie moves the row output O(1) by design
(near-tie scores mean the boundary is tied, not that the content is
similar), and the M4 close-out fixed exactly this inversion in the
chunked-prefill test, where a drift budget silently overroved the audit
(one certified 3.1x-noise near-tie at select_k=8 was rejected as
"flipped-row drift 1.0066" while the CI config sat one seed away from the
same failure at 0.6798).
Instrumentation (in-kernel clock64 phase timers, removed after use) is the
fastest path to a *mechanism* for a slow kernel; profile first, then fix the
measured bottleneck (the attention kernel's 85% bank-conflict share was
invisible from wall time alone).

`compute-sanitizer` (memcheck, racecheck, initcheck) is part of the gate, not
an optional extra — two classes of defect pass functional tests and only
surface under it:

- nvcc **speculates loads past short-circuit guards**: `i < n && a[i]`
  reads `a[i]` regardless of `i < n` once the branch is predicated, and even
  a ternary index gets both arms loaded. Per-token arrays in test drivers
  must be sized to the token count, and bounds-dependent loads must clamp
  their indices arithmetically.
- shared-memory buffers reused across reduction phases (all threads read the
  mean, lane-0s overwrite with the variance) race without a barrier between
  the read and the reuse — scheduling luck passes functional tests.

A third class, found by the M4 close-out's full-suite memcheck sweep: a CUDA
API call whose failure the code deliberately swallows and clears (the M1
rmsnorm's dynamic-smem opt-in probing the device cap, rejected on GB10 for
that kernel's footprint) is still a sanitizer finding — the tool reports the
error return regardless of the application's handling. Never make a call
that can fail: query the driver-computed per-kernel ceiling
(`cudaFuncAttributes::maxDynamicSharedSizeBytes`) and request within it.

Graph dependency cycles need protocol tests and traces as well as memory
sanitizers. In-process ranks share a copy-engine queue, so a waiting copy
or reset can block work needed by another rank's collective. Capture-time
node validation excludes that class of operation; model-declared host
callbacks are subject to their own bounded allowance. The trace and
reproducer are in [the graph-stall investigation](docs/batched_mtp_graph_stall.md).

Sanitizer scope is chosen per phase, deliberately: full-suite memcheck for
orchestration code (pointer/size bugs — it caught two undersized test
buffers that made a graph test pass vacuously), targeted racecheck/initcheck
for new kernel shapes. The loopback worlds under memcheck need their time
budgets lifted (`DGPP_TEST_BUS_TIMEOUT_MS`, `DGPP_TEST_CONSUMER_DEADLINE_S`,
`DGPP_TEST_WAIT_TIMEOUT_MS` — the engine watchdog, the kernel deadline and
every host-side wait: reducers, picks, replay finishes) — instrumented
kernels outlast the release budgets by orders of magnitude, on the baseline
as on any change. Instrumenting vendor kernels (cuBLASLt's cutlass
implementations dominate long benchmarks) buys no coverage of our code and
costs orders of magnitude in wall time; the decision and reasoning are
recorded with the results.

Measured numbers include the exact command, binary revision, driver, firmware,
clock/power context, run count, and variability. `micro_gemm_peak` is a
cuBLASLt heuristic sweep, not a proof of hardware peak. Network claims use
perftest as the authoritative throughput source and the project benchmark for
protocol validation.

**Cross-build numerics gates (since the reassociation rule, §1):** the
transcript md5 is the regression signal only for changes that claim to be
bit-identical (and for MTP against plain, §9). For rounding-level changes
the judges are `scripts/fabric_xcript.py REF NEW` — the first divergent
token, judged by the global top-2 margin in bf16 ulps of the winning logit
(a flip within 1–2 ulps is a coin the hidden state's last rounding turned;
the reference transcript has 14 of 300 picks decided by ≤ 1 ulp) — and
`scripts/fabric_logprob.py NEW REF` over a teacher-forced run
(`glm_gen_check --teacher-file`): per-token log p from the joined
vocabulary slices, perplexity, the mean-NLL delta with a standard error
and a PASS/FAIL at 0.02 nat. Three texts ship (556 tokens of prose; 7,331
of unmemorized technical prose at perplexity ~10.8 — the sensitive one;
6,549 of Conan Doyle at 1.04). The same binary twice must show a delta of
exactly 0: the decode path is deterministic end to end. Fabric runs are
correlated across ranks by BUS GENERATION, never by wall clock (the boxes
disagree by hours; `scripts/fabric_xrank.py`).

## 13. Repository layout

| directory | responsibility |
|---|---|
| `apps/` | Server, model checks, platform probes and transport reproducers |
| `src/engine/` | Session interfaces, eager/graph adapters, speculative decoding, prefix arenas and memory plans |
| `src/models/glm/`, `src/models/qwen/`, `src/models/glm4/` | Model configuration, binding, loading, layers, forward passes and sessions |
| `src/models/` | Shared KDA/DSA state and reference implementations, quantized matrix types |
| `src/kernels/` | CUDA attention, GEMM/GEMV, MoE, sampling, state and prefetch kernels |
| `src/loaders/` | Checkpoint parsing, slicing, weight construction and resident images |
| `src/net/` | TCP, roster, verbs and CollectiveBus |
| `src/serve/`, `src/sched/`, `src/sample/`, `src/text/` | HTTP and journal, scheduling and cache index, sampling math, tokenizer/templates/grammars |
| `src/common/`, `src/core/` | Logging, data types, memory helpers, arenas, streams, graphs and tracing |
| `tests/` | Unit, host, CUDA and Python tests |
| `tools/`, `scripts/` | Reference generators, checkpoint tools, deployment and measurement commands |
| `deploy/` | Example cluster configurations |
| `cmake/`, `dev/` | Build configuration and the x86-to-ARM64 Spark cross-build container |
| `docs/` | Project documentation, measurement summaries and benchmark procedures |

The [Spark cross-build](docs/cross-compiling.md) uses native x86 build tools
with an AArch64 host compiler and CUDA SBSA target libraries. It inherits the
release configuration and builds the server target by default. The wrapper
prints the CUDA and AArch64 C++ compiler versions before each build; target
execution and deployment remain separate steps.

## 14. Validation scope

The v1 sign-off includes 32K-context prefill measurements, process-failure
drills and a one-hour mixed-workload soak. Subsequent model studies record
their own fixture, checkpoint and fabric results. These are measurements
of specific revisions and configurations; wider deployment coverage and
longer reliability runs remain separate work.

If fabric runs show retries, drops or latency spikes, collect node and
switch counter deltas and inspect flow-control settings. Comparisons with
other inference engines are optional. The current work list is in
[docs/next_steps.md](docs/next_steps.md).

### MiMo prefill work reduction experiments

MiMo retains upstream's paged KV, scaled FP8 representation, query-tiled
attention and model-opened thinking. Two opt-in paths skip scalar prefill
vocabulary rows whose logits are unused and stop history-only MTP after KV
append. Neither changes decode verification or grouped prefill outputs.
The head projection changes GEMM shape and needs a numerical gate; the
history path requires bitwise-identical subsequent draft logits. See
[the experiment contract](docs/experiments/mimo-upstream-ports.md).

### Native MiMo MTP experiment

`DGPP_MIMO_NATIVE_MTP=1` selects the three checkpoint heads, each consuming
backbone hidden p-d and token p+1 with attention position p-d. Every head
owns a layer in the paged pool; unselected heads update K/V only. A per-slot
backbone history ring is included in draft rollback and prefix snapshots.
The default remains recursion through head 0. See the
[native contract](docs/experiments/mimo-native-mtp.md) and
two-Spark measurements.

## 15. Primary references

- [NVIDIA DGX Spark platform specifications](https://www.nvidia.com/en-us/products/workstations/dgx-spark/)
- [NVIDIA DGX Spark ConnectX-7 topology and interface mapping](https://docs.nvidia.com/dgx/dgx-spark/spark-clustering.html)
- [NVIDIA DGX Spark CUDA porting notes, including GPUDirect RDMA](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/porting/cuda.html)
- [GLM-5 vLLM KDA state dtype and speculative state handling](https://github.com/ZJY0516/vllm/blob/glm-release/vllm/models/glm5next/nvidia/kda.py)
- [vLLM KDA state-shape and dtype calculator](https://github.com/ZJY0516/vllm/blob/glm-release/vllm/model_executor/layers/mamba/mamba_utils.py)
- [GLM-5 pooled-index and incomplete-tail cache](https://github.com/ZJY0516/vllm/blob/glm-release/vllm/models/glm5next/nvidia/attention.py)
- [vLLM pooled-index insertion, expansion, and quantized-cache semantics](https://github.com/ZJY0516/vllm/blob/glm-release/vllm/model_executor/layers/sparse_attn_indexer_kpool.py)
- [CUDA C++ memory model and thread scopes](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cuda-c-memory-model)
