# Configuration

Start with a [deployment template](../deploy/README.md) for your model and
number of nodes. Keep its settings for the first run: templates often override
the program defaults to fit the model in memory and improve performance.

Put settings shared by your deployments, such as node addresses and cache
directories, in the repository's `.env` file. Put settings for one model,
such as request limits and execution options, in its deployment JSON.
Restart the deployment after changing either file.

The [tuning guide](optimizing_performance.md) compares the effects of
related settings on your users. Use this reference for the JSON keys,
program defaults and model-specific limits.

## Find the setting you need

| I want to… | Start here |
|---|---|
| Choose nodes, network addresses or disk locations | [Site settings](#site-settings) |
| Set the Linux memory compaction policy on dedicated Sparks | [Linux memory compaction](#linux-memory-compaction) |
| Change the API address, model name or streaming behavior | [Deployment and endpoint](#deployment-and-endpoint) |
| Accept larger file uploads or keep them across restarts | [File inputs](#file-inputs) |
| Load a LoRA adapter or expose logits and activations to research tools | [Runtime adapters and research inference](#runtime-adapters-and-research-inference) |
| Change output limits or the space available for parallel requests | [Request capacity and memory](#request-capacity-and-memory) |
| Set repetition, frequency or presence penalties | [Sampling penalties](#sampling-penalties) |
| Reuse work from earlier prompts | [Prefix caching](#prefix-caching) |
| Keep evicted prefix entries on local NVMe | [NVMe cache](#nvme-cache) |
| Keep an existing compatible NVMe cache across server upgrades | [`nvme_cache.reuse_binding`](nvme-cache.md#across-restarts) |
| Balance prompt processing against smooth streaming | [Prefill scheduling](#prefill-scheduling) |
| Change model storage, precision or generation speed | [Execution and performance](#execution-and-performance) |
| Extend a supported Qwen model's context limit | [Extended context](#extended-context) |
| Tune communication or server logs | [Transport and logging](#transport-and-logging) |
| Inspect the settings passed to each server process | [How settings are resolved](#how-settings-are-resolved) |

A few terms used below:

- A **rank** is one server process, normally on one DGX Spark. Rank 0 runs
  the API and coordinates the other ranks. **World size** is the rank count.
- **Prefill** is the model's processing of a prompt before it generates an
  answer. **Decode** is the subsequent generation of answer tokens.
- A **token** is a piece of text used by the model. The **KV cache** stores
  model state for the tokens in active requests. **Context** includes both
  the prompt and the generated answer.
- A **checkpoint** is the set of files containing the model. Its **weights**
  are the learned numerical values used to compute answers.
- **Throughput** is the total work completed per second. A setting that
  improves throughput can still increase **latency**, the time an individual
  request or generation step takes.
- **Speculative decoding** uses a smaller draft computation to propose tokens,
  then checks them with the main model. Accepted drafts can speed up generation.

Names such as `engine.kv_capacity` describe nested JSON fields, not literal
keys containing dots. For example, merge this fragment into the deployment
JSON to change its shared token pool, keeping the other fields already in
its `engine` object:

```json
{
  "engine": {
    "kv_capacity": 32768
  }
}
```

This is a settings fragment, not a complete deployment. The tables below give
defaults when a setting is omitted; check your template for explicit overrides.
Unless marked required, settings are optional. Units are stated in each table.
MiB and GiB are binary memory units.

## Site settings

Scripts load `.env` through [site_env.py](../scripts/site_env.py); shell
scripts use [cluster_env.sh](../scripts/cluster_env.sh). Start from
[.env.example](../.env.example). Set `DGPP_ENV_FILE` in your environment to
read another file. Exported settings override values in that file.
Values are literal, optionally quoted: shell commands and variable references
are not expanded. The helper reads only supported settings and does not copy
credentials such as `HF_ACCESS_TOKEN` into the generated server configuration.

### Nodes and network

Multi-node deployments use RDMA, which lets nodes transfer data directly
between memory regions. RoCE is RDMA over Ethernet. The device and address
settings below select the network used for those transfers. A lane is one
of the parallel network paths used between nodes.

| Setting | What it controls and what to expect | Default |
|---|---|---|
| `DGPP_NODES` | Space-separated node hostnames or IPv4 addresses, in rank order. A deployment uses the first `world_size` entries. Rank 0 runs locally, must reach peers over SSH, and must be reachable by peers at its listed address. Management addresses, fabric addresses or a mixture can work; see [network layouts](networking.md#ssh-and-control-addresses). | Required |
| `DGPP_SSH_USER` | SSH login used on peers to copy binaries and checkpoints, start and stop processes, and collect diagnostics. It needs SSH-key access and permission to write to the configured directories. | Current login if empty or omitted |
| `DGPP_CLUSTER_CONFIG` | Deployment file used when a command has no explicit `--config FILE`. Guided setup saves its selection here. Relative paths start at the repository root. | `deploy/cluster_glm-5.3-flash_nvfp4-fp8_w4.json` |
| `DGPP_HTTP_PORT` | API port on rank 0. Changing it changes the port clients connect to. A deployment's `http.port` takes precedence. | 18080 |
| `DGPP_HTTP_BIND` | IPv4 address on which rank 0 accepts API connections. A deployment's `http.bind_host` takes precedence. Setup's `--http-bind` option sets this without prompting. | `0.0.0.0` |
| `DGPP_FABRIC_PORT` | Rank 0's TCP port for setting up communication between nodes. Peers must reach it; API clients do not use it. | 29970 |
| `DGPP_JOURNAL_PORT` | Rank 0's TCP port for sending ordered work to peers. It must differ from the fabric and API ports. Keep both internal ports private to the cluster. | 29971 |
| `DGPP_ROCE_DEVICES` | One or two local RDMA device names, in lane order. These are device names reported by `discover_roce.py`, not Linux network interface names. Match lane count and subnet order across nodes so they can communicate. | Discover active Ethernet RDMA devices |
| `DGPP_ROCE_GID_INDICES` | One RoCE-v2 network-address index per explicitly selected RDMA device, in the same order. Set these when a device has multiple networks and automatic selection chooses the wrong one; discover values separately on each host. | Automatic RoCE-v2 selection |
| `DGPP_ROCE_PEER_DEVICES` | For nodes cabled to each other without a switch. Per-node only, inside `DGPP_NODE_OVERRIDES`: space-separated `NODE=DEVICE[@GID]` entries, each saying which RDMA device, and optionally which RoCE-v2 GID index on it, leads to one other node of `DGPP_NODES`. With two lanes an entry names a device for each, in lane order: `NODE=DEVICE[@GID],DEVICE[@GID]`. Nodes that are not listed use the lane devices. See [without a switch](networking.md#without-a-switch). | Every peer through the lane device |
| `DGPP_NODE_OVERRIDES` | JSON map of per-node settings, keyed by the exact names in `DGPP_NODES`. Use it when peers need different device names or cache directories. See [.env.example](../.env.example) and [per-node settings](networking.md#per-node-differences). | None |

### Directories and caches

| Setting | What it controls and what to expect | Default |
|---|---|---|
| `DGPP_LOG_DIR` | Base directory on rank 0 for logs, process records and collected peer logs. The launcher adds a subdirectory for each deployment. | `~/dgpp/log` |
| `DGPP_STAGE_DIR` | Base directory on peers for copied development binaries, runtime settings and logs. The launcher adds a deployment subdirectory. Model downloads use a separate cache. | `/tmp/bus4` |
| `DGPP_RELEASE_DIR` | Persistent directory on each node for installed server versions, stored as `dgpp-VERSION`. The SSH login must be able to write here. | `~/dgpp/releases` |
| `DGPP_BUILD_DIR` | Build directory used by scripts. Relative paths start at the repository root. Leave unset to keep serving and testing builds separate. | `build-release` for serving and packaging; `build-ci` for tests, or `build-<preset>` when the test script uses `DGPP_PRESET` |
| `DGPP_DATA_DIR` | Directory for evaluation data. Relative paths start at the repository root. | `data` |
| `HF_HUB_CACHE` | Directory containing downloaded Hugging Face checkpoints. Nodes can share one Hub directory over NFS. Overrides `HF_HOME/hub`. | `HF_HOME/hub`, otherwise `~/.cache/huggingface/hub` |
| `DGPP_HF_CACHE_MODE` | How the downloader prepares peer caches. Choose `shared` to verify each peer's view of one Hub directory over SSH, or `separate` to copy the snapshot to each peer with rsync. The downloader's `--cache-mode` overrides this setting for one run. | `separate` |
| `DGPP_HF_LIMIT_MBPS` | Total Hugging Face download limit in megabits per second across all workers on rank 0. The downloader's `--limit-mbps` overrides it for one run. Peer copies are unaffected. | `0` (unlimited) |
| `HF_HOME` | Base Hugging Face cache directory. DGPP uses its `hub` subdirectory when `HF_HUB_CACHE` is unset. | `~/.cache/huggingface` |
| `DGPP_RESIDENT_CACHE_DIR` | Disk cache of prepared, per-rank weight images that make later starts faster. Keep this on local storage when sharing the Hub cache. Overrides deployment `paths.resident_cache`. | The deployment's path, then `$XDG_CACHE_HOME/dgpp/resident` or `~/.cache/dgpp/resident` |
| `DGPP_NGRAM_CACHE_DIR` | Directory on each node's local NVMe for that rank's [Engram and n-gram tables](#local-n-gram-tables). Independent of the resident weight images. | Empty or unset uses the checkpoint directly |

Stage and release directories must be absolute or begin with `~/`, without
spaces or shell syntax. `~/` expands on each node. Log and stage subdirectories
depend on the deployment file's path; `scripts/dgpp-cluster paths --config FILE`
prints the effective locations. An explicit `--log-dir` is used as-is.

### Memory and diagnostics

These site settings affect the launcher or individual server processes. Use
the same compute and collective settings on every rank. See
[operations](operations.md) for how to read the logs.

| Key | What it controls and what to expect | Default |
|---|---|---|
| `DGPP_RESIDENT_CACHE_VERIFY` | Verify weight payloads when loading prepared images. `0` skips the payload check but keeps structural checks. | Enabled |
| `DGPP_MLOCK` | The server tries to lock process memory into RAM. `off` skips this attempt. The server still raises the soft limit for locked memory. | Attempt locking |
| `DGPP_NO_SWAP` | `1` launches each rank in a systemd user scope that prohibits swap. Requires a working user manager on each node. | `0` |
| `DGPP_LOG_LEVEL` | Minimum log level, from most to least verbose. Choose `trace`, `debug`, `info`, `warn` or `error`. | `info` |
| `DGPP_BUS_TIMELINE` | `1` logs collective timing summaries at INFO, including graph windows and prefill reductions. | Off |
| `DGPP_BUS_TIMELINE_DUMP` | Directory for each rank's collective timestamps in `bus_gens_rank<r>.tsv`. Detailed profiling takes precedence. | Unset |
| `DGPP_DENSE_GEMV_ROWS` | Upper row count for dense projections that use the GEMV path on supported models. Accepts 1 through 4096. | 4 |
| `DGPP_DSV41_DENSE_GEMV` | Set to `1` to use four-row GEMV chunks for DeepSeek-V4.1 dense decode projections and the output head. Rounding can change answers. Unset to restore the default. | Unset |
| `DGPP_DSV41_EAGER_FOLD` | Set to `1` to use host-driven reductions for DeepSeek-V4.1 eager execution. Unset to restore stream-ordered reductions. | Unset |

### Local n-gram tables

To keep embedding lookups local while sharing a Hugging Face cache over NFS,
add this line to the launcher's `.env` on rank 0.

```dotenv
DGPP_NGRAM_CACHE_DIR="~/.cache/dgpp/ngram"
```

On upgrade, keep your existing Hub and resident image paths. Neither
`DGPP_HF_CACHE_MODE` nor `DGPP_NGRAM_CACHE_DIR` moves resident images or
changes their keys. If the checkpoint already lives on NVMe, you can leave
`DGPP_NGRAM_CACHE_DIR` unset and continue to read the original shards.
Changing the table cache directory requests a separate copy. The loader
only checks the selected directory.

Choose an absolute path or a `~/` path on local NVMe. Each node expands
`~/` using its own home directory. Use `DGPP_NODE_OVERRIDES` for different
mount points. For a direct `dgpp-serve` invocation, export the variable on
each node. NFS and SMB destinations are refused. If staging fails, the
loader stops with an error.

On the first start, each rank copies only its own embedding rows and block
scales. Allow about 94.4 GiB per node for DeepSeek-V4.1-Flash-1214 on two
nodes, 47.2 GiB on four nodes or 19.1 GiB for Qwen4-35B-A3B-FP8 on one node, in addition to the
resident weight images. DeepSeek-V4.1 maps the local Engram tables.
The one-node RadixArk Hy4.1-flash NVFP4 template maps four BF16 Engram
tables and needs another 119 GiB of local space. Its multi-node templates
keep the tables resident on their owning ranks.
Qwen3.8-Flash-Next and Qwen4 map the local file with `engine.ngram_table`
set to `mmap`, or load it into device memory with `resident`. Models
without these embeddings skip the cache. Alternate table checkpoints
selected by `engine.engram_source` or `engine.ngram_table_model` work
the same way.

For a mapped local file, `engine.ngram_cache_keep_mib` lets the operating
system keep pages it just read at startup. The budget applies per node to
the end of the first table, which includes the block scales when present.
The first lookup has little time to overlap computation. Later DeepSeek
tables can load rows while the intervening layers run. The pages remain
reclaimable. Reduce the budget on memory-constrained nodes. The default
of zero retains the previous eviction hints.

Keep the checkpoint and any Engram JSON sidecar available. At startup the
loader checks the source file versions and byte ranges, then verifies the
local payload checksum. It rebuilds incomplete or corrupt entries and
publishes each new file atomically. A new revision or rank layout can
create new files. There is no automatic eviction. To reclaim space, stop
deployments using the directory and remove obsolete `.ngram` files.

## Linux memory compaction

For dedicated inference hosts, we recommend setting
`vm.compaction_proactiveness = 0` on **rank 0 and every peer**. On a
Spark the CPU and GPU share memory bandwidth. When Linux moves pages in
the background, one slow rank can make the whole cluster wait during
decode, even with zero swap.

This [Linux policy](https://docs.kernel.org/admin-guide/sysctl/vm.html#compaction-proactiveness)
affects every process and every model on the host. Zero disables proactive
scans. Linux can still compact memory to satisfy allocations. On shared
machines, check with the administrator first because other applications
may need large contiguous blocks. DGPP leaves this setting to the host
administrator. Neither `.env` nor deployment JSON controls it.

### Install and verify

Run these steps once per host, including any node you add later. Record
the current value for rollback and check for an existing site policy.

```bash
sysctl vm.compaction_proactiveness
```

From the checkout or extracted release, install the
[example file](../deploy/99-dgpp-inference.example.conf). If a peer has
only the server binary, copy the example there first and use its local
path in the `install` command. Preserve any existing local overrides.

```bash
sudo install -o root -g root -m 0644 deploy/99-dgpp-inference.example.conf \
    /etc/sysctl.d/99-dgpp-inference.conf
sudo sysctl -p /etc/sysctl.d/99-dgpp-inference.conf
sysctl -n vm.compaction_proactiveness
```

The last command should print `0` immediately and again after the next
reboot. No DGPP restart is needed. If the value changes at boot, check
the [sysctl.d loading order](https://www.freedesktop.org/software/systemd/man/latest/sysctl.d.html)
for a later file setting the same key.

### Roll back

Remove the file you installed and restore the value recorded on **that
host**. This example assumes the previous value was `20`.

```bash
sudo rm /etc/sysctl.d/99-dgpp-inference.conf
sudo sysctl -w vm.compaction_proactiveness=20
```

## Deployment and endpoint

A deployment JSON needs `model` and `world_size`. The other fields in this
section are optional. Select it with `--config FILE`; wrapper scripts pass
that choice to their child commands. The [deployment catalogue](../deploy/README.md)
lists the supported model and node combinations.

| Key | What it controls and what to expect | Default |
|---|---|---|
| `model` | Hugging Face repository ID, such as `HawkBearPig/GLM-5.3-Flash-NVFP4-FP8`. Selects the checkpoint, tokenizer and chat template. Use a repository ID, not a local path or a generic quantization name. | Required |
| `world_size` | Number of participating ranks. Documented deployments use 1, 2 or 4 nodes, taking that many entries from `DGPP_NODES`; Ergo also runs at 3, 5 and 6 ([placement](ergo_plan.md)). More ranks divide the model's work and memory across nodes. Startup fails if too few nodes are listed, the model cannot be split across that many ranks, or memory is insufficient. | Required |
| `release` | Installed DGPP software version to run on every node. Use it to upgrade or roll back the server; it does not select a model revision. Versions live under `DGPP_RELEASE_DIR/dgpp-VERSION`. `--release` overrides this field; `--bin` overrides binary selection. | Empty: use the development build |
| `http.bind_host` | IPv4 address that accepts API connections on rank 0. `127.0.0.1` accepts local connections, a LAN address selects that interface, and `0.0.0.0` listens on all IPv4 interfaces. This does not select the RDMA network. The server provides no authentication or TLS. | `DGPP_HTTP_BIND`, otherwise `0.0.0.0` |
| `http.port` | API port, from 1 to 65535. Change client URLs when changing it. Must differ from the fabric and journal ports in a multi-node deployment. | `DGPP_HTTP_PORT`, otherwise 18080 |
| `http.max_body_bytes` | Largest HTTP request body accepted, in bytes; must be positive. Larger values allow bigger documents or histories but do not raise the model's token limit. Oversized requests receive HTTP 413 before tokenization. Memory grows with received data; the full limit is not allocated for every connection. `--http-max-body-bytes` overrides it. | 268435456 (256 MiB) |
| `http.stream_flush` | How quickly ready output reaches a streaming client. `pass` checks during the regular 25 ms poll; `wake` also wakes the HTTP loop as soon as output is ready. `wake` can reduce delivery delay at the cost of more CPU work and socket sends. `--stream-flush` overrides it. | `pass` |
| `http.sse_ping_interval` | Seconds of stream silence before a keep-alive comment is sent, including during queueing and prefill. This helps keep idle streams open through clients and proxies; it does not extend engine deadlines. Accepts 1–2147483647, or `-1` to disable. The server flag `--sse-ping-interval` overrides the file; a request's `sse_ping_interval` overrides the server setting. | 30 seconds |
| `tokenizer.word_cache_entries` | Number of short text pieces whose token IDs rank 0 caches across requests, from 0 to 10000. Repeated text may tokenize faster; mostly unique text pays extra cache overhead. `0` disables the cache. It uses bounded host memory and preserves token IDs. | 0 |
| `paths.resident_cache` | Deployment-specific directory for prepared weight images, which speed later starts and consume extra disk space. `DGPP_RESIDENT_CACHE_DIR` takes precedence. | `$XDG_CACHE_HOME/dgpp/resident` or `~/.cache/dgpp/resident` |
| `ports.metrics` | Metrics port on each peer's own node address, from 1 to 65535; `0` disables it. Lets monitoring collect each peer's step, prefill and memory-pool measurements. Rank 0 includes its own measurements at `/metrics/prometheus`. Must differ from fabric and journal ports. This is the only `ports` key allowed in a deployment template. See [per-rank metrics](openai-compatibility.md#per-rank-families). | 0 (off) |
| `engine.model_alias` | Model name advertised by `/v1/models`, responses and health status. Clients must send this exact name in their `model` field or receive HTTP 404 `model_not_found`. The loaded checkpoint is still selected by `model`. | Empty: use the `model` repository ID |
| `engine.reasoning_in_content` | Include reasoning in response `content`, separated by the model's `</think>` marker, rather than in `reasoning_content`. Enable for clients that need the combined format. Reasoning itself remains enabled. | false |
| `engine.model_call_text` | Write a tool call from the conversation history into the prompt exactly as the model wrote it, when the client returns the same arguments in another key order or spelling. The prompt then repeats the cached reply and the turn does not read it again. Only an equal value is replaced. Applies to models whose template writes argument text as given (Amazon Ergo, NemoChonk). See [Tool calls in the history](prefix-cache.md#tool-calls-in-the-history). | true |

The word cache is configured through JSON only and starts empty after a restart.
Longer text pieces bypass it. It speeds tokenization, not model prefill or
decoding. See [tokenization](tokenization.md#optional-word-cache) for entry-size
and memory limits. Long-word tokenization is already bounded without this cache.

To reduce stream delivery delay, merge `"stream_flush": "wake"` into the
deployment's existing `http` object. This applies to all requests on rank 0;
requests cannot override it. Maintenance polling and keep-alive timing remain
in place. Use the [HTTP output delivery procedure](http-stream-flush.md) to
compare client latency, CPU use and throughput.

### Request preparation

Request preparation always uses a fixed pool on rank 0, with one thread per
configured `engine.max_concurrency` slot. There is no separate worker-count
setting. Workers sleep when idle, and ready requests proceed to admission
without waiting for earlier preparations. When every worker is occupied,
later requests wait in the bounded preparation queue. Preparation and file
completions wake HTTP in both stream-flush modes.

Queued, running and completed preparations together are limited to
`engine.max_concurrency + engine.queue_limit` requests and a 1 GiB retained
payload budget. Exhaustion returns HTTP 503 `preparation_busy`. The byte budget
includes request bodies, prepared tokens/images and allowances for per-choice
metadata. Reservations remain charged through generation and response
completion; temporary parser/frontend scratch and the existing file store
are additional. Increasing engine concurrency also increases possible preparation
CPU and memory demand.

### File inputs

`engine.file_inputs` is an optional object controlling uploads through
`POST /v1/files` and files attached to chat requests. All limits are positive
integers. These limits are separate from the HTTP body limit and the model's
token capacity; a request must satisfy all applicable limits.

| Key | What it controls and what to expect | Default |
|---|---|---|
| `engine.file_inputs.directory` | Upload storage directory on rank 0. Set a persistent directory to keep uploaded files across restarts. Empty uses a temporary store for the server process. | Empty |
| `engine.file_inputs.pdf_command` | PDF-to-text executable, run directly without a shell. Install `poppler-utils` on rank 0 for the default command. PDF processing fails if the executable is unavailable. | `pdftotext` |
| `engine.file_inputs.max_file_bytes` | Maximum size of one uploaded or inline file. Raise it to accept larger individual files, with more storage and processing work. | 52428800 (50 MiB) |
| `engine.file_inputs.max_request_bytes` | Maximum combined file size in one chat request. Raise it to allow more or larger attachments in the same request. | 52428800 (50 MiB) |
| `engine.file_inputs.max_text_bytes` | Maximum extracted text, applied both per file and across a request. Limits how much text preprocessing may produce; exceeding it rejects the input. | 134217728 (128 MiB) |
| `engine.file_inputs.max_storage_bytes` | Maximum total bytes in the upload store. New uploads are rejected when they would exceed it; increase it or delete unused files to make room. | 1073741824 (1 GiB) |
| `engine.file_inputs.pdf_timeout_ms` | Maximum time for one PDF extraction. Larger values allow slower documents but can occupy a preprocessing worker for longer. | 120000 ms |
| `engine.file_inputs.workers` | Number of preprocessing threads, from 1 to 256. More workers can process file requests in parallel but use more CPU and memory. This does not add model execution slots. | 4 |

See [file inputs](openai-compatibility.md#file-inputs) for supported formats and
request examples.

## Runtime adapters and research inference

DGPP can load compatible low-rank adapters alongside the base checkpoint and
expose logits and activations through a separate research worker. These features
currently support GLM-5.3 DSA on one, two or four ranks and default to disabled.
The [adapter guide](runtime-adapters.md) covers the bundle format, serving
example, worker interface and required execution settings.

| Key | What it controls and what to expect | Default |
|---|---|---|
| `engine.research_tools` | Enables target inspection and the separate research worker for full-vocabulary logits, last-position activations, generation and token scoring. The worker processes one request at a time. This flag does not expose raw tensors through the serving HTTP API. | false |
| `engine.runtime_adapters` | Enables low-rank adapter execution in serving or candidate installation in a research worker. Adapter buffers, kernels and collectives require this flag. Serving retains the existing 1–16 request slots. Requires the [supported execution settings](runtime-adapters.md#supported-execution-settings). | false |
| `engine.runtime_adapter_path` | Bundle directory containing `dgpp_adapter.json` and `adapter_model.safetensors`. Required for serving with `runtime_adapters=true`; a nonempty path requires that flag. The cluster launcher resolves relative paths beside the deployment JSON and stages both files on every node. Research workers receive candidates through their control protocol instead of this path. | Empty |
| `engine.runtime_adapter_verify_weights` | Recompute all base weight SHA-256 hashes before loading a serving adapter. Requires `runtime_adapters=true`. When false, startup checks metadata hashes, revision, file names/sizes and adapter factors without reading weight contents for verification. True reads the entire checkpoint on every rank and can add minutes to startup; progress is logged per shard. Research workers always compute a full fingerprint for export. | false |

Serving an adapter does not require `research_tools`. Capturing baseline
logits does not require `runtime_adapters`. The research flag has no effect on
ordinary serving execution. With runtime adapters disabled, serving allocates
no adapter buffers and runs no adapter kernels or collectives.

Adapter serving supports CUDA graphs, MTP, prefix caching, FP8 KV, BF12 weight
storage and vocabulary-sharded embeddings. The shipped Mixed346 deployment
needs only the adapter flag and path added; its other settings stay unchanged.
The adapter does not impose the research worker's concurrency or prompt-length
limits on serving. Size the serving slots and shared KV pool below for the workload.

## Request capacity and memory

Connections, queued requests, active requests and shared KV tokens have
separate limits. See [context and admission](optimizing_performance.md#context-and-admission)
and [concurrency and queueing](optimizing_performance.md#concurrency-and-queueing)
for how they interact. Startup checks the combined
[memory plan](operations.md#memory-on-a-serving-node) on each node.

| Key | What it controls and what to expect | Default |
|---|---|---|
| `engine.max_concurrency` | Maximum actively executing requests, from 1 to 16, subject to the model and speculation limits below. More slots can improve total throughput but need more working memory and can increase each request's latency. | 8 |
| `engine.kv_capacity` | Size of the shared KV pool in tokens, rounded to model block boundaries. Live requests and cached prefixes use this pool. The model's positional limit still applies to each request. | 8192 tokens |
| `engine.default_max_tokens` | Output budget including reasoning when the client omits the limit. DGPP caps it at the remaining context. An explicit [Chat Completions](openai-compatibility.md#chat-completions) limit overrides it and must fit in full. | 256 tokens |
| `engine.queue_limit` | Maximum requests waiting for a slot or memory. Further arrivals receive HTTP 503 `overloaded`. A larger queue absorbs bursts but allows longer waits without adding processing capacity. | 64 |
| `engine.max_connections` | Maximum open HTTP connections on rank 0, including idle connections and streams. Excess connections receive HTTP 503. Size this separately from active request slots. | 64 |
| `engine.admission` | `full` reserves the prompt and output budget before starting. `grow` extends the reservation during generation. It can reclaim idle cache entries and, on exhaustion, end the youngest request with `finish_reason` set to `length`. | `full` |
| `engine.admission_window` | Number of answer tokens reserved at a time under `grow`; must be positive. Larger increments reserve more unused space but need fewer reservation updates. Has no effect with `full`. | 256 tokens |
| `engine.kv_dtype` | Storage format for cached model state. Lower precision can save memory and change answers. See [KV formats](#kv-formats) for model support. | `bf16` |
| `engine.memory_headroom_gib` | Memory in GiB that the startup check leaves free on each rank in addition to the plan and driver page records. Accepts 0 to 64. | 0 |

[`/v1/models`](openai-compatibility.md#chat-completions) reports the
shared pool and the effective per-request context limit, which includes
the formatted prompt and generated output.

Speculation also uses extra computation rows per request; each row represents
work for one token position. Native MTP uses
`1 + mtp_depth` rows before any lookup tail. GLM-5.3-Flash, full GLM-5.3,
GLM-4.7, MiMo, Flint, Hy4.1-flash and DeepSeek support up to 32 decode rows; Qwen, MiniMax and Inkling 2 support up to 64.
The engine batches shapes that fit and can fall back to one request at a time
for others. Startup reports the selected capacity and rejects unsupported
configurations. See [drafting and verification](operations.md#drafting-and-verification)
for examples.

### KV formats

The deployment's `engine.kv_dtype` applies to the model's cache. Weight
storage is separate. For supported Qwen models, see also
[attention precision](#attention-precision).

| Model | Cache formats and scope |
|---|---|
| [Ling 3.3 Flash](model_cards/Ling-3.3-flash.md) | `bf16` for the latent cache, rotary channels and pooled index keys. The four-rank template also stores the [DSpark drafter's](model_cards/Ling-3.3-flash.md#speculative-decoding) latents in BF16. |
| GLM-5.3 and GLM-5.3-Flash | `bf16`, `fp8` or `fp4` for the latent cache. The index stays FP8. |
| [Hy4.1-flash](model_cards/Hy4.1-flash.md#kv-cache) | `bf16` (templates) or `fp8` for the latent cache on both Tencent and RadixArk. FP8 attention reads E4M3 codes directly. Rotary channels and sparse index keys stay BF16. |
| MiMo, Flint and Ergo | `bf16` or `fp8`. Ergo keeps sliding layers and draft rows in BF16. |
| NemoChonk Flash and Nano | `fp8` required for sparse layers. |
| [MiniMax M3.1 Flash](model_cards/MiniMax-M3.1-Flash.md#numerical-recipe-and-drafting) | `bf16` or `nvfp4` (also accepted as `fp4`). The latter selects Q8KV4 attention. |
| Qwen3.8-Flash-Next and Qwen4-35B-A3B | `bf16` or `fp8` with a scale per token and KV head. |
| Qwen3.5-122B and Qwen3.8-27B | `bf16` or `fp8` for full-attention layers. FP8 uses the checkpoint's scales where supplied and unit scales otherwise. See the [27B FP8 comparison](model_cards/Qwen3.8-27B-FP8.md#measurements). |
| GLM-4.7, Inkling 2 Mini, Dory and Muse Glimmer | BF16 cache. |
| DeepSeek | The model defines its own cache formats. |

### Prefix caching

The prefix cache saves model state for matching beginnings of prompts. It can
avoid reprocessing a shared system prompt or an earlier part of a conversation.
Its memory budget is separate from the KV token pool.

| Key | What it controls and what to expect | Default |
|---|---|---|
| `engine.prefix_cache_gib` | Per-rank memory budget for saved prompt state in GiB. `0` disables the prefix cache. The number of slots depends on the model, node count and draft settings. See [snapshot sizing](prefix-cache.md#size-for-the-working-set). | 1.5 GiB |
| `engine.prefix_min_tokens` | Earliest prompt position at which any snapshot may be saved. Higher values keep short probes and requests from replacing longer cached conversations. Shorter prompts can still reuse matching entries. `0` allows snapshots at every supported cut. | 1024 tokens |
| `engine.prefix_head_snapshots` | Save an extra snapshot where the conversation's opening ends: after the tools and the system prompt, before the first user message. This can help a new conversation or a client that shortened its history reuse that prefix. A second one stands at the first message boundary past `prefix_min_tokens` when that comes earlier, for requests that share the tools but not the system prompt. Each uses a cache entry. Disabled on DeepSeek's bounded prefill path, which cannot take extra cuts. | true |
| `engine.prefill_sparse_cuts` | With prefix caching enabled, prefill normally stops at every eligible message boundary. Set `true` to combine short messages into fewer forward passes. Keep the last eligible message boundary and the stops needed for tools, opening and document snapshots. Cache lookup still checks every eligible cut. | false |
| `engine.prefix_partial_hits` | Allow suffix prefill to start between the prompt's usual cuts. Families that cache only KV rows can reuse part of a longer entry after a prompt edit. Other families can reuse a whole entry when the prompt extends it. Both paths use entries in memory and can change prefill chunk boundaries. See [Hits inside an entry](prefix-cache.md#hits-inside-an-entry). | true |
| `engine.prefix_shared_read` | Let concurrent text chats reuse a common opening as soon as one reader saves it. Can reduce duplicate prefill at the cost of delaying the waiting requests. Requires `prefix_head_snapshots: true` and automatic or positive `prefill_budget_tokens`. Sharing depends on cache capacity and a compatible cut. See [Openings read once](prefix-cache.md#openings-read-once). | false |
| `engine.prefix_tail_snapshots` | Keep a finished answer's cache entry at its last token when the answer ended partway through a multi-token decode step. The next turn of the conversation then reuses the answer instead of reading it again. Applies to model families that can save a request's state behind its current position (Amazon Ergo). See [Answers that end inside a step](prefix-cache.md#answers-that-end-inside-a-step). | true |
| `engine.prefix_pin_max_pct` | How much of the cache `prompt_cache_key` pins may protect, as a percentage of the arena's slots and of the NVMe slab's pages. While the pinned entries stay within it, unpinned entries are evicted first. Past it a pin protects nothing and plain least-recently-used order applies, so one client cannot pin the whole cache against everyone else. `100` lets pins always protect and `0` ignores pins. Every rank runs rank 0's value. | 50 |

**Sparse prefill cuts.** Set `engine.prefill_sparse_cuts` to `true` or pass
`--prefill-sparse-cuts` to enable it. Use `--no-prefill-sparse-cuts` to
restore the default. Check `prefix_cache.sparse_cuts_on` in `/v1/metrics`.

The scheduler applies `engine.prefix_min_tokens` and chooses stops before
assigning cache slots. With a positive prefill budget, a request with
`prefix_cache: false` uses the same stops as a cold cached request, even
when slots are scarce or the prompt fits in one tick. With a zero budget,
an opted-out request can skip those stops.

Larger chunks can delay decode steps for other chats. A cache hit can also
resume at a boundary that cold prefill skipped. The resulting change in
chunk sizes can affect rounding and change a greedy answer at a near tie.
See [snapshot positions](prefix-cache.md#the-entry-floor-and-the-head-cut)
and [sparse prefill](prefix-cache.md#fewer-stops-in-long-conversations)
for details on reuse.

### NVMe cache

The `nvme_cache` block is a top-level deployment key beside `engine`. It keeps
the prefix-cache entries memory evicts, the snapshot and the KV blocks it
pins, in one preallocated slab file per rank on local NVMe, and restores an
entry before a later matching request prefills its suffix. Startup checks the
directory, the free space and the minimum size on every rank and refuses to
boot when they do not fit, and `dgpp-serve --memory-plan` runs the same check.
[The cold tier](nvme-cache.md) describes what is stored, how entries move and
how retention works.

```json
"nvme_cache": {
  "enabled": true,
  "path": "~/dgpp/nvme-cache",
  "capacity_gib": 64
}
```

| Key | What it controls and what to expect | Default |
|---|---|---|
| `nvme_cache.enabled` | Turns the cold tier on. Requires `engine.prefix_cache_gib` above 0 (the tier holds what the arena evicts) and a positive `capacity_gib`. Rank 0's value is applied on every rank. | false |
| `nvme_cache.path` | Directory for the slab files, created at startup if missing. Choose one on every node's local NVMe. Each rank keeps `<path>/<binding>/rank<N>.slab` on its own node, where the automatic binding names the build version, the checkpoint, the deployment's effective settings and the slab geometry, with the index and the page checksums beside it. Another model or configuration served from the same node gets its own binding directory. Startup names other bindings' slabs left in the directory and their size. Remove them to reclaim the disk. | `~/dgpp/nvme-cache` |
| `nvme_cache.required_mount` | Optional absolute mountpoint that must contain the cache on each rank. Existing symlinks are resolved; a directory without a mount, a different containing mount, or unavailable mount metadata refuses startup before cache creation. A nested mount is different storage and must be named explicitly. Empty disables the assertion. This verifies placement in the process's mount namespace, not the device or physical NVMe backing. See [container storage](nvme-cache.md#storage-placement-and-containers). | empty |
| `nvme_cache.capacity_gib` | Size of each rank's slab in GiB. Retention evicts the least recently used entries so the slab never grows past it. Must hold at least one entry at the request context limit plus its snapshot (startup names the number) and must fit the filesystem's free space beside a 1 GiB reserve. Every rank runs rank 0's value. | 0 |
| `nvme_cache.min_tokens` | The shortest entry worth keeping cold, in prompt tokens. Shorter entries stay memory-only. `0` keeps every entry memory keeps, which `engine.prefix_min_tokens` already floors. | 0 |
| `nvme_cache.chunk_mib` | One staging slice in MiB, from 4 to 4096. Two slices of device work move per scheduler tick, so this paces a spill or restore against the decode step (128 MiB per tick at the default) and sizes the staging buffers in the memory plan (4 × chunk + 8 MiB). A slice must hold one cache block. Every rank runs rank 0's value. | 64 |
| `nvme_cache.max_ops` | Spills and restores started but not yet committed by the world, from 1 to 256. A started entry is busy, never evicted, until its commit, so a higher bound protects more freshly taken entries on a slow device at the cost of slots the arena cannot reclaim meanwhile. Every rank runs rank 0's value. | 4 |
| `nvme_cache.reserve_gib` | Free space the pre-flight leaves on the slab's filesystem, in GiB. Startup refuses a capacity that would cut into it. | 1 |
| `nvme_cache.persist` | Keep the slab across restarts. A start under the same binding (the same build version, checkpoint, effective settings and slab geometry) adopts the previous run's entries when every rank holds the same index, so switching models and back finds the earlier model's entries, while a build upgrade starts fresh by default. Use `reuse_binding` to select existing entries across upgrades. Under another binding, and with `false`, the slab starts fresh. Each entry is bound to the checksums of its pages when it was written: an entry whose pages a later run reused before a crash, or whose token ids are unreadable, is dropped at startup rather than restored. Entries with image inputs and spills in flight at shutdown are not kept. | true |
| `nvme_cache.reuse_binding` | Select an existing 16-character lowercase hexadecimal binding directory across build or settings changes. Requires `enabled` and `persist`. Rank 0 sends this selection to every rank; it must exist on each node. The operator asserts that model artifacts and cached-state interpretation remain compatible. Format, geometry, checksum and world-agreement checks remain active; rejected reuse refuses startup without clearing the selected cache. See [reuse across upgrades](nvme-cache.md#across-restarts). | empty (automatic binding) |
| `nvme_cache.allow_buffered` | Allow RAM-backed storage (tmpfs, ramfs, hugetlbfs) and filesystems that refuse direct I/O. Off, startup refuses these placements because they consume memory outside the model's budget. RAM-backed storage is detected independently of whether `O_DIRECT` is accepted. This does not bypass `required_mount`. For tests and experiments only. | false |
| `nvme_cache.op_timeout_s` | Give up on a spill or restore that makes no progress for this many seconds (a stuck device or filesystem): the op fails, a request waiting on the restore prefills cold, and the staging buffer the stuck call holds returns when the call does. `0` waits forever. The stall is logged at 30 s and every minute regardless. Every rank runs rank 0's value. | 120 |

## Prefill scheduling

These limits govern how much prompt work can run between scheduling
decisions. [Prefill and streaming](optimizing_performance.md#prefill-and-streaming)
explains the effects on new requests and ongoing answers.

- **Automatic sizing.** Omit the two token budgets and both latency targets
  to use the program defaults. Positive budgets cap automatic sizing.
  Set either target to `0` to disable just that objective.
- **Fixed budgets.** Set both targets to `0` and supply a positive busy
  budget. Give the idle budget the same value for a single cap, or a
  larger value to allow more work while idle.
- **Full-prompt admission.** Set `prefill_budget_tokens` and
  `prefill_idle_budget_tokens` to `0` to disable budgeted interleaving.
  This is independent of `engine.admission`, which controls KV reservations.

Positive budgets must satisfy the model's alignment and chunk limits.
The startup log and `service.admission` in `/v1/metrics` report the
effective policy. Restore the template's values for any fields it sets
explicitly when reverting a change. See `engine.prefill_sparse_cuts` under
[Prefix caching](#prefix-caching) to stop prefill chunks only at snapshot-capable
message boundaries.

**NemoChonk Flash on four nodes.** The [standard template](../deploy/cluster_nemochonk-flash-422b-a24b-preview_mxfp4-bf16_w4.example.json)
keeps the BF16 backbone and enables the in-pass prefix checkpoint. The
[fast template](../deploy/cluster_nemochonk-flash-422b-a24b-preview_mxfp4-bf16_w4_fast.example.json)
also sets `engine.nemochonk_prefill_wy` and
`engine.nemochonk_prefill_mxfp8` to `true`. These independent switches
are lossy. They can change logits, greedy answers and continuations from
cached prefixes. They leave decode and draft arithmetic unchanged.
Use the [optional GB10 build](nemochonk_plan.md#building-the-optional-wy-kernels)
on every rank for WY. Without those kernels, requesting WY fails at startup.
MXFP8 alone works with a standard build. See the
[precision comparison](model_cards/NemoChonk-Flash-422B-A24B-Preview.md#fast-prefill)
and [four-node benchmarks](model_cards/NemoChonk-Flash-422B-A24B-Preview.md#four-node-performance)
before enabling either option.

Both templates allow up to seven adaptive proposals for a solo request
and three per request in a packed batch. From position 131,072 their
[adaptive solo policy](nemochonk_plan.md#adaptive-verification) uses a
minimum marginal row cost of 6.5 ms for greedy verification. It requires
at least eight three-proposal trials and 60% full-prefix acceptance to
grow beyond three. Sampled decoding retains its own history rule.

Both templates gather new arrivals for up to 6 ms,
wake the HTTP writer on output, and start idle prefill at 16,384 tokens.
A short request may wait for that pass to finish. For a smaller idle
pass, lower `prefill_chunk_tokens`, `prefill_idle_budget_tokens`,
`prefill_idle_initial_tokens` and `prefill_idle_floor_tokens` together.
Turn off `nemochonk_prefill_checkpoint` below 8,192. The precision
switches apply to single text passes of 4,096, 8,192, 12,288 or 16,384
rows. Mixed, image and other pass sizes use the original precision.

| Key | What it controls and what to expect | Default |
|---|---|---|
| `engine.prefill_budget_tokens` | Shared token budget for prompts in a pass during generation. `-1` selects automatic budgeting, `0` disables budgeted interleaving and a positive value supplies an explicit cap. | -1 (automatic) |
| `engine.prefill_idle_budget_tokens` | Idle token budget. `0` derives a ceiling of up to 4,096 tokens with automatic busy budgeting, or uses the explicit busy budget. A positive value must be at least the busy budget. | 0 (derive from busy policy) |
| `engine.prefill_chunk_tokens` | Maximum prompt tokens per model pass. `0` uses the model's own limit. Positive overrides must be multiples of 1,024 up to 16,384 for [four-rank NemoChonk Flash](nemochonk_plan.md), 4,096 for other NemoChonk deployments or 8,192 for [Ergo](ergo_plan.md). Other families have fixed limits. Larger chunks can require more working memory. | 0 (model limit) |
| `engine.nemochonk_prefill_checkpoint` | On [four-rank NemoChonk Flash](nemochonk_plan.md#in-pass-prefill-checkpoints), save the last reusable prefix during the final text prefill pass. Requires `prefill_chunk_tokens` of at least 8,192. A large enough scheduler budget can avoid a second pass, at the cost of a longer wait for a new arrival. | false |
| `engine.nemochonk_prefill_wy` | **Lossy.** Use [chunked WY recurrence](nemochonk_plan.md#optional-precision-for-long-text-prefill) on single text passes in multiples of 4,096 rows. Requires Flash TP4, a chunk limit divisible by 4,096 and the optional GB10 kernels. | false |
| `engine.nemochonk_prefill_mxfp8` | **Lossy.** Use [MXFP8 projections](nemochonk_plan.md#optional-precision-for-long-text-prefill) for the same passes on Flash TP4. Requires a chunk limit divisible by 4,096. Adds about 3.88 GiB per rank with 16K rows. Works independently of WY. | false |
| `engine.decode_gap_target_ms` | Soft target for the time between a request's token-producing generation steps, from 0 to 3,600,000 ms. `0` disables this target. | 1000 ms |
| `engine.first_token_target_ms` | Soft target from arrival to first token, including queue time, from 0 to 3,600,000 ms. `0` disables this target. | 3000 ms |
| `engine.prefill_initial_tokens` | Starting automatic chunk size before timing measurements, from 1 to 1,073,741,824 tokens. Adjusted to alignment, capacity and the idle ceiling. Larger values can increase the first chunk's duration. | 256 tokens |
| `engine.prefill_idle_initial_tokens` | Automatic starting chunk when the controller has no cost sample and no decoder or eligible arrival needs a turn. Accepts 0 to 1,073,741,824 tokens. Zero inherits the busy start. Alignment and the idle cap still apply. Larger values may delay the next arrival. | 0 |
| `engine.prefill_idle_floor_tokens` | Minimum automatic chunk size after measuring cost when nothing is decoding or waiting for a free slot, from 0 to 1,073,741,824 tokens. Rounded down to alignment and capped by the idle ceiling. `0` uses the minimum alignment. | 1024 tokens |
| `engine.prefill_latency_headroom_pct` | Percentage of the time allowance left unused to absorb timing variation, from 0 to 50. More headroom selects smaller chunks and reduces the chance of missing a target, at a throughput cost. | 15% |
| `engine.prefill_growth_factor` | Maximum increase in chunk size relative to measured work, from 2 to 4. Larger values try bigger chunks sooner but can overshoot the latency target. | 2 |
| `engine.prefill_cost_recovery_pct` | Weight given to a newly observed lower cost, from 1 to 100. Larger values grow work sooner after conditions improve; smaller values recover cautiously. Higher observed costs take effect immediately. | 25% |
| `engine.prefill_early_admission` | Allow queued text to join ongoing prefill and share execution with generation. This can reduce arrival waits. When omitted, the engine selects the default based on support for mixed execution. With `false`, short prompts normally use the remaining budget. A request that [waited for a shared opening](prefix-cache.md#openings-read-once) can still join ongoing prefill to keep its place. A zero prefill budget disables interleaving. | Automatic, enabled on supported serving engines |
| `engine.admission_gather_ms` | How long an idle engine waits after the first arrival to collect a burst, from 0 to 1000 ms. A short wait can make requests start together and improve batching, while adding that delay to a lone arrival. Applies only with no queued or running work. `0` starts immediately. | 3 ms |
| `engine.prefill_group` | Process compatible prompts that have no cached state together. This can improve throughput when requests arrive in a burst. `false` processes them separately, avoiding numerical changes that very short prompts can see when grouping selects a different matrix computation. | true |

The [scheduler design](continuous-batching.md#current-shared-execution-and-policy)
describes how DGPP shares the budget across requests and how a decoder
that joins an ongoing prefill can share its larger idle chunks.

## Execution and performance

[Muse Glimmer NVFP4](model_cards/Muse-Glimmer-1.5-30B-NVFP4.md) uses
`kv_dtype=bf16`, `activations=native`, `mtp=false` and its separate
`dflash_model`. The checkpoint provides static input scales for the MLP
and BF16 activation inputs for attention. The assistant uses
`dflash_weights=checkpoint` and `draft_head=screen`.

The [NVFP4A16 Hybrid](model_cards/Muse-Glimmer-1.5-30B-NVFP4.md#nvfp4a16-hybrid)
templates use the same assistant and set `activations=bf16` and
`bf16_weights=bf12`. The hybrid always uses BF16 activation inputs.
The loader packs the embedding and head losslessly, then releases their
BF16 buffers. Set `bf16_weights=checkpoint` to keep them uncompressed.
The 4,096-token idle floor amortizes weight expansion for long prompts
and can increase the time a new arrival waits for the current chunk.

Many of these settings apply only to a particular model. See
[applying and comparing changes](optimizing_performance.md#applying-and-comparing-changes)
for how to test an override.

Choose [graph execution](#graph-execution-and-batching),
[weight storage](#weight-storage-and-placement),
[prefill precision](#prefill-computation-and-precision),
[attention precision](#attention-precision),
[speculative decoding](#speculative-decoding), [extended context](#extended-context)
or [advanced kernel tuning](#advanced-kernel-tuning).

BF16, FP8 and FP4 are number formats with different precision and storage
costs. **Quantization** stores values at lower precision to save memory or
work, and can change answers. The lossless `bf12` format is different: it
compresses BF16 weights without changing their values. A **head** is the
model's final computation that scores possible next tokens; **experts** are
specialized parts of the model selected to process particular tokens.
**Activations** are intermediate values passed between model computations.
**Tensor cores** are GPU hardware that accelerates matrix multiplication.

Even without quantization, different chunk and batch sizes can change
floating-point rounding. Claims about identical outputs apply to the validated
execution shape. Use [numerical checks](numerics.md) when changing that shape;
see also [accuracy and correctness](../README.md#accuracy-and-correctness).
Measured results belong in [benchmarks](benchmarks.md); they are not guarantees
for every workload.

### Graph execution and batching

A CUDA graph records GPU work for reuse, reducing the CPU work needed to
launch each generation step. Batching runs several requests together.

| Key | What it controls and what to expect | Default |
|---|---|---|
| `engine.decode_graph` | Replay recorded GPU work during generation to reduce launch overhead. On one node this also selects the engine that keeps model weights resident rather than streaming layers. Required for native MTP. Retain the value in the matching serving template. | false |
| `engine.graph_batch_min_live` | Active-request count at which decode switches from individual to batched graphs. Lower values start batching sooner, which may improve throughput but can compute unused padding rows. `0` chooses `min(2, max_concurrency)`; explicit values must be 1 through `max_concurrency`. | 0 (automatic) |
| `engine.compact_batches` | Use the smallest compatible recorded batch for active requests, reducing unused work when some slots are empty. Some computation paths retain padding for numerical consistency; block drafters and confidence-based schedules keep their physical slot mappings. See [compact graph batches](operations.md#compact-graph-batch-mappings). | true |
| `engine.sampling_candidates` | Number of likely tokens gathered per rank on the fast sampling path, from 1 to 256. Smaller values do less routine work but may need more expensive full-gather fallbacks. Fallback preserves the sampling distribution; this does not limit the client's `top_k`. | 128 |

### Weight storage and placement

These settings affect model memory, startup work and the amount of data read
during generation. They do not select a different checkpoint unless stated.

| Key | What it controls and what to expect | Default |
|---|---|---|
| `engine.bf16_weights` | Storage for supported BF16 weights. [Hy4.1-flash](model_cards/Hy4.1-flash.md) accepts `checkpoint` and `bf12`. The Tencent BF16 template uses `bf12` for eligible projections, routed experts, Engram and the output head. Reduce its shared KV capacity to 65,536 or less when switching to `checkpoint` on four Sparks. RadixArk uses lossless BF12 for eligible BF16 tensors and keeps its NVFP4 experts packed. Ling 3.3 Flash accepts `checkpoint` and `bf12+bf16` for selected KDA, sparse attention, dense feed-forward and vocabulary projections. NemoChonk Flash and Nano accept `checkpoint` or `bf12+bf16`. `checkpoint` keeps the original form. `bf12` uses a lossless 12-bit form, reducing weight reads and usually memory use, but prefill must unpack it. `bf12+bf16` keeps both forms for faster decode without unpacking during prefill, using extra memory. Values and decode results are preserved. The [Ergo EXL3 v2 template](model_cards/Ergo-EXL3-3.08bpw-v2.md) sets `bf12` for the exact output head. Both ordinary decode and DSpark verification read the packed weights. Qwen retains both forms even with `bf12`; already-FP8 weights are unaffected. DeepSeek-V4.1 and DeepSeek-V4 pack their lm heads (the tensor-core decode form reads the 12-bit companion; the bf16 bytes stay resident for prefill). Inkling 2 with its draft model needs `bf12+bf16` to read each attention matrix once in a verify pass of more than eight rows: with `bf12` alone such a pass reads it once per eight rows. See the model notes in [operations](operations.md). | `checkpoint` |
| `engine.dense_weights` | Qwen's dense-projection storage. `checkpoint` keeps the shipped formats. `fp8` converts supported BF16 projections to FP8 at load time, saving memory and weight reads but introducing quantization error that can change answers. On Qwen3.8-27B this includes the BF16 vocabulary head; its templates enable it. Expert quantization is unchanged. Other families ignore this setting. | `checkpoint` |
| `engine.attention_weights` | Full GLM-5.3 only: `checkpoint` keeps shipped attention projections; `int4` converts selected projections to 4-bit weights at load time. This saves memory and generation bandwidth but is lossy and can change answer quality. Other families ignore it. Validate quality before using it. | `checkpoint` |
| `engine.embed_sharding` | Full GLM-5.3 and DeepSeek embedding-table placement. `replicated` keeps the full table on every rank. `vocab` divides vocabulary rows among ranks, saving memory but adding communication for token lookups. Other families ignore it. | `replicated` |
| `engine.ngram_table` | Placement of Qwen3.8-Flash-Next and Qwen4 n-gram embeddings and Hy4.1-flash Engram tables. Hy4.1-flash accepts `mmap` only on a single rank with NVFP4 experts. `resident` keeps them in device-accessible memory. `mmap` reads rows through the host page cache, saving resident memory at the cost of storage access. DeepSeek-V4.1 always maps its Engram tables. See [local n-gram tables](#local-n-gram-tables) to put the backing files on NVMe. | `resident` |
| `engine.ngram_table_model` | Hugging Face `ORG/NAME` repository supplying the n-gram table when the main Qwen checkpoint omits it, as with the AutoRound hybrid. Only table tensors come from this repository. It must be available in the model cache. | Empty: use the main checkpoint's table |
| `engine.engram_source` | Hugging Face `ORG/NAME` of the matching DeepSeek-V4.1 base release. The 1017 EXL3 pack reads the embedding tables from `deepseek-ai/DeepSeek-V4.1-Flash-1017`. [Avifenesh 2.8 bpw](model_cards/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw.md) reads those tables and the Engram projections from `deepseek-ai/DeepSeek-V4.1-Flash-1214`. The downloader fetches shards 47 and 48 with the metadata needed to generate the Engram sidecar. The server uses the source's sidecar if the pack has none. Refused for other families. | Empty uses the checkpoint's own tables |
| `engine.ngram_cache_keep_mib` | MiB of the first [local mapped table](#local-n-gram-tables) to leave in the OS page cache after staging or verification. Requires `DGPP_NGRAM_CACHE_DIR` to have an effect. Qwen tables in device memory are unaffected. | 0 |
| `engine.ngram_prestage` | With Qwen's `ngram_table: "mmap"`, and with DeepSeek-V4.1's Engram tables (always mmap'ed), fetch the next prefill chunk's table rows while the current chunk runs: the next chunk's rows are hashed from its host ids behind the current chunk's last tokens and gathered on a side stream; the next chunk takes them when its identity matches. Overlapping the work reduces waiting without changing values (a 32K DeepSeek-V4.1 prefill had 110–160 ms of the gather exposed per 4,096-token chunk). `false` uses sequential staging. | true |
| `engine.fp8_head` | Qwen FP8 vocabulary-head computation: `gemv` processes rows in chunks; `mma` uses a streaming tensor-core computation. `mma` can improve performance and uses the same head reduction across row counts, but does not remove numerical differences earlier in the model. Requires `dense_weights: "fp8"`; NVFP4 templates select `mma`. | `gemv` |
| `engine.qwen4_fp8_batch_parity` | On one Spark with Qwen4-35B-A3B-FP8 and FP8 dense weights, use the solo reduction order across decode widths and process each prefill request at its own width. This can lower throughput at higher concurrency. Early prefill admission defaults to off in this mode. An explicit `prefill_early_admission` takes precedence. Equivalent to `--qwen4-fp8-batch-parity`. | false |
| `engine.mtp_expert_format` | Qwen MTP draft-expert checkpoint layout. Use `fp8` for the NVIDIA release's separate FP8 experts, or `bf16_fused` for the RadixArk release's combined BF16 tensors, which are converted to FP8 at load time. The Qwen3.5 MoE release uses `bf16` for separate BF16 draft experts, converted to block FP8 at load time. This changes draft proposals; the target still verifies them. Match the checkpoint layout so the loader can read it. Other families ignore it. | `fp8` |

### Prefill computation and precision

These settings change how prompts are processed. Options that reduce precision
can shorten the wait for the first token, but can also change the answer.
Keep the template's choices unless you have measured both speed and quality.

| Key | What it controls and what to expect | Default |
|---|---|---|
| `engine.prefill` | DeepSeek-V4.1 prefill mode. `bounded` processes the whole prompt in the encoder and only the final window in the decoder, following the model's serving recipe. `exact` processes every row through every layer for reference comparisons and costs more work. Other families ignore it. | `bounded` |
| `engine.dory_loops` | Dory1.0-4B: override the recurrent block's loop count. The exact path leaves this unset and runs the checkpoint's own `n_recurrent_loops` (2); the block's weights are shared, so more loops cost time, not memory. Naming a count changes what the engine computes. Other families refuse it at startup. | the checkpoint's value |
| `engine.dory_kv_cache` | Dory1.0-4B: the recurrent K/V policy. `per_loop` gives every loop of the recurrent block its own paged K/V planes — the exact path. `last_loop` shares one plane per layer and keeps only the last loop's rows: the pool at half the planes, and the earlier loops' history gone (lossy; one cold prefill is unaffected, decode and prefix reuse of a mid-loop state are not). Other families refuse it at startup. | `per_loop` |
| `engine.prefill_dense` | `auto` selects the family policy: the weight tile for DeepSeek-V4.1, the existing streaming/large-row BF16 bridge for Qwen MXFP8. Explicit `tile` and `streaming` select either form. The DeepSeek-V4.1 prefill walk's dense projections (the attention's q/kv/o projections, the indexer's, the Engram projection, the draft's main projection): `tile` runs them on the fp8-weight tile GEMM, `streaming` on the decode rows' streaming form, which re-reads each weight once per 128 rows and ran a prompt's 4096-row chunks at a quarter of the tile kernel's rate. Both place the same bf16(e4m3 × scale) weights and accumulate in fp32 in different orders: equal within rounding, not bitwise, so a prefill row's value depends on the form, never on the chunk cut. Measured on DeepSeek-V4.1-Flash-1017 on four nodes (2026-10-18): cold prefill 0.480 / 1.415 / 4.045 / 15.328 s at 512 / 2K / 8K / 32K tokens against 0.514 / 1.572 / 4.715 / 17.916 streaming (−14 % at 8K and 32K); decode untouched. Qwen3.8 MXFP8 attention and shared-expert prefill can also select the tile path (resident E8M0 or F32 scales); `streaming` retains their existing streaming/large-row BF16 bridge path. Decode dispatch is unchanged. Other weight forms ignore the key. | `auto` |
| `engine.prefill_fold_overlap` | The DeepSeek-V4.1 prefill walk's boundary folds overlapped with compute: a walk of 512 rows or more on a multi-rank world runs each layer as two row blocks (the boundary a row of the request's block grid nearest the middle), so every all-reduce of one block lands under the other block's attention, mHC site, router or expert accumulation, and block B's MoE fold under the next layer's block A. Bitwise the one-block walk (the attention takes the second block as it takes any chunk; the MoE's phased form runs the same kernels per row). Under the bounded prefill the encoder layers overlap; the decoder's replay segments are shorter than a block pair. Measured on DeepSeek-V4.1-Flash-1017 on four nodes (2026-10-18): see the model card. Other families keep their own overlap (GLM, DeepSeek-V4). The Qwen prefill walk has none and ignores the key. | `true` |
| `engine.prefill_replicate_attention` | On four nodes, DeepSeek-V4.1 Flash can keep all encoder attention head shards on each rank. With bounded native prefill, tiled dense projections, fold overlap and 512 index selections, each rank computes all heads for its own query rows. This reduces communication and repeats fewer projections across prompts. Allow extra device memory per rank for the replicated weights. The decode head partition and the on-disk weight caches stay unchanged. | `false` |
| `engine.decode_pdl` | The decode graph's kernel-to-kernel edges as programmatic dependencies: a kernel's blocks are scheduled as its predecessor's blocks exit and wait, before their first read, for the predecessor's completion, so each launch's ramp overlaps the previous drain. Only kernels that carry the wait take the edge (the registry in `engine/graph_pdl.hpp`); others keep plain edges. A collective that carries a runtime adapter's values releases the kernel behind it once its own data is staged, and that kernel reads its factor beside the network round trip. Arithmetic unchanged. `false` leaves every edge plain. | `true` |
| `engine.prefill_window` | The DeepSeek-V4.1 prefill walk's window attention (the sliding window over the ring and the chunk's own rows): `flash` runs it on the flash listed attention kernel the main source uses, which reads a tile's keys once into shared memory per slab; `scalar` runs the partial kernel the decode window runs, which reads them once per thread. The two sum each row's window scores in different fp32 orders: equal within rounding, not bitwise (the model test gates the forms against each other; the decode audit walks the scalar form). The scalar kernel held 12 % of a 32K prefill. Other families ignore the key. | `flash` |
| `engine.decode_window` | The DeepSeek-V4.1 decode step's window attention (the 128-key sliding window over the ring): `flash` runs it on the flash listed attention kernel, split eight ways like the scalar form (one 16-token tile per block), on a side stream beside the main source's kernel (the two read disjoint caches and write disjoint partials; the finish joins them); `scalar` runs the scalar partial kernel split eight ways in line, the form until 2026-10-19. The two differ in the window's fp32 summation order, the rounding class the decode audit certifies. The DSpark draft block's rows take the same form (before 2026-10-20 they kept the scalar kernel: 131–170 µs a draft layer). | `flash` |
| `engine.collective_transport` | The fabric's transport for the latency-class collectives (the decode step's recorded folds and the pick's stream collectives): `write` lays every row out as 512-byte self-describing chunks (31 lanes of bf16 and a trailer with the chunk's hash and generation), RDMA-writes it into each peer's write ring, and folds it with a grid of warps as the chunks prove themselves — no door cells, claim rounds, acks or credits; `send` is the form until 2026-10-19 (payload and doorbell SEND pairs claimed by one block, hash-gated, acked and credited). `flag` keeps the `write` row, staging and proof and changes the wait. The sender writes each lane's run in parts of 16 KiB or more, at most four, with a 16-byte arrival flag behind each part on the same queue pair. One thread per peer and lane in each block polls the flag while the rest of the block stands at a barrier, so nothing reads a part while the NIC fills it. The warps then read, prove and fold that part while the next one is on the wire. All three fold bitwise alike; the prefill's bulk collectives and the eager one-shot are unaffected. | `write` |
| `engine.expert_parallel` | Assign whole routed experts to each rank on Amazon Ergo. The default is `false`. On two or four nodes the 256 experts divide evenly. The [five-node hybrid](ergo_plan.md#five-ranks-with-four-tensor-parallel-shards) adds one routed-expert rank to four TP ranks. Leave `engine.ergo_activation_gather` off when using [whole-expert parallelism](ergo_plan.md#whole-expert-parallelism). |
| `engine.ergo_token_owned_decode` | On four-rank Ergo with two flag lanes, assigns MoE token rows to ranks for concurrent decode graphs with at least three rows. Single-request graphs use replicated folds. Enabling it reserves one additional collective node per MoE layer per graph variant. | `false` |
| `engine.ergo_activation_gather` | Ergo on several ranks: each rank holds every expert's down projection by its output rows instead of its input columns. The ranks then exchange their slices of an expert's activation, each computes its own columns of the expert's output, and the columns are gathered. A token sends 10,240 values a layer to each peer in place of 73,728, so a prefill chunk's exchange is about half as long and a wide verify pass is shorter. A one-row pass makes three exchanges a layer where it made one and runs about 5 % longer. A rank reads the same bytes per token either way. The setting has a resident image of its own (ten minutes a rank on first boot) and replaces `ergo_token_owned_decode`. Results differ from the default placement by rounding: a row's value is rounded once instead of summed from four rounded parts. | `false` |
| `engine.prefill_bf16_partials` | Qwen3.8 AutoRound hybrid and DeepSeek-V4.1 with `prefill_activations` at `native`: store intermediate expert outputs in BF16 instead of FP32 during prefill. This halves their memory traffic and can speed prefill, with extra rounding that can change answers. For DeepSeek-V4.1 it is the form the release's reference code has, where every expert projection returns BF16 rows, applied to each rank's share of an expert. With `prefill_fp8_experts` on the Qwen4 family, the routed experts' down projection also writes BF16 rows. The AutoRound template and the DeepSeek-V4.1-Flash-1017 template enable it. | false |
| `engine.prefill_fold_scales` | Qwen3.8 AutoRound hybrid: apply expert quantization scales to BF16 weights before multiplication. This changes rounding and can change answers. It is a performance experiment; recorded measurements found no speed gain and templates leave it off. | false |
| `engine.prefill_fp8_gemm` | Qwen with `dense_weights: "fp8"`: use FP8 tensor cores for eligible block-FP8 dense prefill projections instead of expanding their weights to BF16 first. Smaller projections and unsupported scale grids retain their existing computation paths. Quantizes activations and can change answers. Independent of KV-cache and attention precision. The AutoRound template enables it. | false |
| `engine.prefill_fp8_experts` | Qwen4 family: re-encode the routed experts at load so that every 128 x 128 block has a power-of-two scale, and run the prefill's routed multiplies on the block-scaled FP8 tensor cores against activations rounded to FP8 with a power-of-two scale per 32 values. The server no longer expands those weights to BF16 for prefill. The re-encode rounds every routed expert weight again, by up to about 6 % of its value, and decode reads the re-encoded weights too, so the setting changes the model's answers in prefill and in decode. Measured on Qwen4-35B-A3B on one Spark, see the [model card](model_cards/Qwen4-35B-A3B-FP8.md#the-expert-re-encode). The templates leave it off, and the one-Spark Qwen4-35B-A3B template lists it at `false` beside `prefill_bf16_partials`. It does nothing for a release whose routed experts are not block-FP8, and the resident image and the config digest both follow it. | false |
| `engine.prefill_fp8_per_tensor` | Qwen3.8-27B: make extra FP8 weight copies with one scale per matrix and use them for prefill. Can speed matrix multiplication but requires substantial additional memory, about 23 GiB at the 27B shape. The added quantization can change answers, including greedy completions. | false |
| `engine.prefill_activations` | Prefill activation precision for Qwen3.8-27B and DeepSeek-V4.1. `bf16` keeps intermediate inputs in BF16 and expands quantized weights for multiplication. `native` applies the checkpoint's own activation recipe to prompt rows. For Qwen3.8-27B that is its FP8 or mixed NVFP4/FP8 recipe, which allows faster tensor-core work without repeated weight expansion. For DeepSeek-V4.1 the input of every FP8 and MXFP4 multiply is rounded to FP8 with a power-of-two scale per 32 values, as the release's reference code does, and an expert's output takes its route weight before the down projection. `native` can change answers through rounding. The 27B templates and the DeepSeek-V4.1-Flash-1017 template enable it. Decode keeps BF16 activations. An EXL3 pack and every other family accept only `bf16`. | `bf16` |
| `engine.activations` | Target activation precision for both prefill and decode. NemoChonk Flash and Nano require `native` for MXFP8 inputs to routed experts. [Nano](model_cards/NemoChonk-Nano-95B-A7B-Preview.md) also uses MXFP8 inputs for each projection with a supplied `qscale_weight`. `native` uses dynamic MXFP8 dense projections and dynamic NVFP4 routed experts on MiniMax, and on Inkling 2 the checkpoint's expert input recipe: NVFP4 inputs with the four-over-six block scale choice on the NVFP4 layers and MXFP8 inputs on the MXFP8 layers. `bf16` keeps the comparison path. Independent of `kv_dtype`: MiniMax `nvfp4`/`fp4` cache storage also selects Q8KV4 attention, while `bf16` retains BF16 attention. Other families accept only `bf16`. MiniMax DSpark follows this setting for its MXFP8 context K/V and transformer projections; its auxiliary matrices and draft attention/cache retain BF16 precision. | `bf16` |
| `engine.windowed_kv` | Inkling 2 only. Bound BF16 storage for local visits and uniformly sliding DFlash2 layers. In-memory prefixes share window pages when the memory plan allows it. NVMe snapshots carry their window history inline. See [Inkling 2 cache sizing](model_cards/Inkling-2-Mini.md#serving). | false |
| `engine.window_prefix_histories` | Target number of independent full sliding histories for an in-memory `windowed_kv` prefix cache. From 0 to 4,096. Zero estimates one prompt cut per request slot plus one each for enabled head and tail snapshots. The target applies to growth from shared prefill space. It cannot lower the capacity bought by `prefix_cache_gib` or exceed the original combined memory plan. The tightest rank limits growth. | 0 |
| `engine.loop_guidance` | Inkling 2 only. Runs the layers after the looped core a second time for every token, on the states the first pass over the core left, and moves a request's logits away from that readout's: `(1 + s) * logits - s * readout` at the request's strength `s`, before penalties, bias, grammar and temperature. The model's own keys, values and draft inputs are unchanged, so a request at strength 0 gets the model's own output and the prefix cache serves every strength. The second run has K/V planes and convolution state of its own (six of each on Inkling 2 Mini, about 12 % more K/V memory a token) and runs for prompt and generated tokens alike whatever a request's strength. | `false` |
| `engine.loop_guidance_strength` | The strength of a request that sends no `loop_guidance_strength`. Range 0 to 2. | `0` |

See the [Qwen3.8-27B NVFP4 model card](model_cards/Qwen3.8-27B-NVFP4.md)
and [AutoRound notes](qwen38_autoround_int4_plan.md) for measured tradeoffs.

### Attention precision

On [Hy4.1-flash](model_cards/Hy4.1-flash.md#kv-cache), set `engine.kv_dtype`
to select native attention for the whole session. With `fp8` both prefill
and decode use E4M3 queries and probabilities with the cached E4M3 latents.
This includes DFly proposals and verification. With `bf16` both phases
use BF16. Omit `engine.prefill_attention` and `engine.decode_attention`
or set each to the same value as `engine.kv_dtype`. The server rejects
a conflicting setting before loading the weights.

On the Qwen models below, `engine.kv_dtype` selects [cache storage](#kv-formats).
The following settings control computation during prefill and decode.
With both at their defaults, an FP8 cache uses BF16 attention arithmetic. Selecting FP8 attention uses cached
E4M3 values directly for the query/key and probability/value products, with
FP32 softmax and accumulation. The additional query and probability
quantization can change answers.

| Key | What it controls and what to expect | Default |
|---|---|---|
| `engine.prefill_attention` | `bf16` or `fp8` for Qwen3.5-122B, Qwen3.8-27B, Qwen3.8-Flash-Next and Qwen4-35B-A3B. `fp8` requires FP8 KV storage. | `bf16` |
| `engine.decode_attention` | `bf16` or `fp8` for Qwen3.8-Flash-Next and Qwen4-35B-A3B, including draft and verification rows. `fp8` requires FP8 KV storage. Long contexts can benefit, while short single-request decode can be faster with `bf16`. | `bf16` |

Flash-Next supports FP8 attention with MTP and prefix caching. The
attention settings are independent of `dense_weights`.

For example, this Flash-Next fragment enables FP8 cache storage and native
prefill attention while keeping BF16 decode arithmetic:

```json
{
  "engine": {
    "kv_dtype": "fp8",
    "prefill_attention": "fp8",
    "decode_attention": "bf16"
  }
}
```

Set `decode_attention` to `fp8` to evaluate native decode as well. Set both
attention options to `bf16` to use FP8 storage with BF16 computation.
The [Flash-Next measurements](qwen_fp8_kv_plan.md#validation-2026-10-17)
cover kernel timings and a full-checkpoint smoke comparison.

### DeepSeek-V4.1 index budget

On every compressed-KV layer DeepSeek-V4.1-Flash attends only the entries
its indexer selects: `index_topk` of them per query, chosen on the reindex
layers from a candidate pool of `candidate_topk_blocks` blocks of
`candidate_block_size` entries that the candidate layer scores once per
query. The checkpoint ships 512 entries out of a 2048 × 8 pool. These keys
replace those values for a deployment; every rank applies the same budget
(the config digest and the settings record carry it). A wider budget shows
each query more of its context — the lever against a sparse attention
missing what a long input holds — and changes the model's answers, not only
its speed: the released weights were trained at 512. The DeepSeek-V4.1 family
alone takes these keys; other families refuse them.

| Key | What it controls and what to expect | Default |
|---|---|---|
| `engine.index_topk` | Compressed-KV entries each query attends on a compressing layer: a power of two up to 2048, the select networks' bound. Above the checkpoint's value every query reads more cache rows and the selection ranks a wider list; below the visible entry count (short prompts) nothing changes. Measured on DeepSeek-V4.1-Flash-1017 at 2048 against 512 (2026-10-18, four nodes, the same binary): short-context decode level, cold prefill 9 % (2K) to 48 % (32K) longer, decode at 32K–512K of context 3–8 % slower per pass, quality unchanged; the 1017 template ships the checkpoint's 512. | 0: the checkpoint's (512) |
| `engine.candidate_topk_blocks` | Blocks the candidate layer keeps per query for the reindex layers to select among: a power of two up to 2048. Blocks × block size must hold at least `index_topk` entries. | 0: the checkpoint's (2048) |
| `engine.candidate_block_size` | Entries per candidate block, 1 to 1024. Scored as a block (its maximum), kept or dropped whole. | 0: the checkpoint's (8) |

### Speculative decoding

Native multi-token prediction (MTP) uses the model's draft layers. DFlash2
uses a separate draft checkpoint. Both propose tokens that the main model
checks before returning them. Speculation can speed generation when enough
drafts are accepted; rejected drafts add work.

**Greedy** generation always picks the most likely next token. **Sampled**
generation draws tokens using the client's temperature and other sampling
settings. A draft can use a different selection rule from the final answer.

Draft-only changes affect acceptance and speed while verification preserves
the main model's output probabilities. Sampled answers can still differ from
run to run. These controls do not change the client's sampling settings.
Greedy-output comparisons still need the same validated execution shape,
as described above.

| Key | What it controls and what to expect | Default |
|---|---|---|
| `engine.mtp` | Enable native MTP drafting and verification. Can reduce generation time but uses draft state and extra computation. Requires `decode_graph: true`; cannot be combined with `dflash_model`. | false |
| `engine.mtp_depth` | Native MTP chains support 1–5 draft tokens per step. [Four-rank NemoChonk Flash](nemochonk_plan.md#adaptive-verification) supports up to seven with adaptive per-request MTP scheduling and defaults to three. [Hy4.1-flash](model_cards/Hy4.1-flash.md#dfly21) accepts 1–7 DFly proposals and uses three with per-request verification in all its templates. MiniMax and Inkling 2 require their bundled seven-proposal draft block. More drafts can produce more accepted tokens per pass, but use extra verification rows and can waste work. Values above 1 require MTP. DeepSeek templates set their supported block depth explicitly: V4.1 uses 4 and V4 uses 5. | 1; when omitted with DeepSeek, MiniMax, Inkling 2 or NemoChonk, use the checkpoint's draft block size |
| `engine.mtp_draft` | Draft choice for sampled requests. `sampled` draws from the draft distribution. `greedy` proposes its most likely token. Both use exact verification but can have different acceptance rates. `auto` selects greedy for DeepSeek-V4-Flash, DeepSeek-V4.1-Flash and Ergo (their DSpark block's argmax out-proposes a draw at the request's own temperature) and sampled for other native families except Hy4.1-flash. Hy4.1-flash supports only greedy proposals and accepts either greedy or sampled target requests. A request that draws its drafts takes the scheduled verify depth only under `engine.mtp_schedule_drawn`. DFlash2 on the other families uses sampled for `auto`. Greedy client requests are unaffected. | `auto` |
| `engine.mtp_draft_temperature` | Draft sampling temperature as a multiple of the client's temperature, greater than 0 and at most 4. Lower values make proposals more concentrated; higher values spread them out. This changes draft acceptance, not the target output distribution. Applies to sampled MTP and DFlash2 proposals. | 1.0 |
| `engine.mtp_verify` | Verification rule for sampled drafts. `token` checks them one at a time. `block` checks them jointly and can accept more tokens, while preserving the target distribution. It falls back to token verification where the block rule cannot be used. Greedy requests are unaffected. | `token` |
| `engine.mtp_head` | Full GLM-5.3 draft vocabulary head. `checkpoint` uses the main head's storage form; `fp8` adds an FP8 copy at load time to reduce draft-head reads. Uses extra memory and can change acceptance, while the main verifier stays unchanged. Other families ignore it. | `checkpoint` |
| `engine.draft_head` | How supported draft heads search the vocabulary. `exact` scores all tokens. `screen` first uses a small approximate copy to select candidate blocks, then scores those blocks with the served weights. This reduces draft work but can miss a useful proposal; verification still uses the full head. DeepSeek-V4 has its own screened head. MiniMax's draft and Inkling 2's bundled draft always score all tokens: their recurrent heads move tokens a shortlist would leave out. Inkling 2 with a DFlash2 draft (`dflash_model`) screens like the Qwen families. | `exact` |
| `engine.draft_head_blocks` | Maximum candidate blocks examined with `draft_head: "screen"`, from 1 to 64. Each block has 128 vocabulary entries. More blocks cost more work but reduce the chance of missing a useful draft. | 32 |
| `engine.draft_vocab` | Qwen3.8 AutoRound hybrid only: path to a one-dimensional int32/int64 `.npy` file of token IDs the draft may propose. A smaller vocabulary reduces draft-head reads but can lower acceptance. Main-model verification is unchanged. [build_draft_vocab.py](../tools/build_draft_vocab.py) builds a candidate set. | Empty: whole vocabulary |

#### Adaptive verification depth

Instead of always checking every draft, the scheduler can stop at the depth
whose expected accepted tokens justify its cost. These are advanced tuning
settings; use your deployment's measured values.

| Key | What it controls and what to expect | Default |
|---|---|---|
| `engine.mtp_schedule` | Choose how many leading drafts to verify from their predicted acceptance and the cost settings below. Requires graph execution with MTP or DFlash2. Supports DSpark, DFlash2 and native MTP confidence estimates. Sampled requests use it with greedy proposals. To schedule drawn proposals, enable `engine.mtp_schedule_drawn`. Can avoid wasted verification work. Cannot be combined with `dflash_batch_rows` or `lookup_tail`. Qwen at 16 slots and MTP depth 3 exceeds the available graph variants; leave it off there. | false |
| `engine.mtp_schedule_row_ms` | Estimated milliseconds for one verification row; must be greater than 0. Higher row cost makes extra drafts less attractive. Set from measurements of the deployment: a sweep of fixed depths gives the row cost as the slope of the pass time and the base as its intercept (DeepSeek-V4.1-Flash-1017 on four nodes, 2026-10-18: 5.17 ms per row on a 31.1 ms base; the template carries 5.2 / 31.1). | 8.0 ms |
| `engine.mtp_schedule_base_ms` | Estimated fixed milliseconds per pass, including draft work; must be nonnegative. Higher fixed cost makes accepting several tokens in one pass more valuable. Used with row cost to estimate throughput. | 28.0 ms |
| `engine.mtp_schedule_lambda` | Value assigned to decode time, in tokens/ms. Higher values demand more expected benefit before checking another draft. `0` derives an initial value as `1 / (base_ms + row_ms)`; a positive value supplies the floor for adaptation. | 0 (derived) |
| `engine.mtp_schedule_min_depth` | Fewest drafts verified per scheduled step, up to the loaded draft width. Higher values force more checking even when confidence is low. With `0`, DFlash2, DSpark on Ling, Ergo, MiniMax or DeepSeek V4.1, and Inkling 2's draft model can verify the pending token alone and still draft a new block. Other chained MTP drafters and schedules with `engine.mtp_schedule_max_live` need at least 1. | 1 |
| `engine.mtp_schedule_options` | At most this many scheduled verify depths, from 0 to 6: the engine spreads them evenly between `engine.mtp_schedule_min_depth` and the draft width, always keeping the full block (three on a 4-draft block are 1, 3 and 4). `0` takes every depth the graph-variant budget holds. Fewer options round a policy depth up to the next one, never down: the DeepSeek EXL3 template pins three because its confidence under-reads the third row on code, where the depth-2 option cost 8 % of the tokens a step (2026-10-23). `1` keeps the full block alone, which with `engine.mtp_schedule_max_live` verifies the whole block for a request running alone and the minimum depth when requests share a pass. | `0` |
| `engine.mtp_schedule_max_live` | Past this many live requests (decoding or prefilling), a step verifies and drafts only `engine.mtp_schedule_min_depth` tokens: the pass a fixed depth of that minimum would run. A reduced depth otherwise still drafts the whole block, and with several requests sharing a pass the deeper verify can cost more than it returns. `1` schedules the depth for a request running alone and leaves concurrent steps at the minimum. A request's first step back under the limit verifies the drafts the minimum step left it and drafts the whole block, and the scheduled depth resumes on the step after. Chained drafters only (not a block drafter). `0` applies the schedule at any concurrency. | 0 |
| `engine.mtp_schedule_per_request` | Choose each request's verification depth independently on DeepSeek V4.1, Ergo, Hy4.1-flash, MiniMax and NemoChonk Flash. Requires `engine.mtp_schedule=true` and `engine.mtp_schedule_min_depth=0`. The batch verifies the draft rows most likely to be accepted, up to a total captured at startup. A fresh request or one without a confidence estimate verifies its full block. A step that also prefills keeps one depth for the batch. DeepSeek V4.1 and Ergo share one executable per shape across both replay events. MiniMax keeps two copies. The four-slot Ergo templates use 52 verify graphs and 12 tails for steps that also prefill, about 1.46 GiB per rank. | false |
| `engine.mtp_schedule_best_option` | `true`: when the depth the schedule wants lies between two recorded depths, a step takes the one of the larger expected gain, the drafts' predicted survival weighed against the time of their verify rows. Without it a step takes the next deeper recorded depth and verifies rows the schedule had judged not worth their time. It changes how many drafts a pass verifies and never the output. | `false` |
| `engine.mtp_schedule_adapt` | Update the value of decode time from committed tokens and modeled pass cost. This helps depth follow the workload and concurrency. On Hy4.1-flash, this also enables [batch cost estimates and output budget caps](hy41_projection.md#scheduling-dfly-across-a-batch) for greedy TP4 per-request verification at depth three with up to eight slots. `false` uses the fixed configured or derived value. | true |
| `engine.mtp_schedule_sampled_scale` | Scale predicted acceptance for the sampled requests that follow the schedule, from 0 to 1: those using greedy drafts, and those using drawn drafts under `engine.mtp_schedule_drawn`. Smaller positive values are more conservative and tend to verify fewer drafts. `0` disables depth scheduling for sampled requests and verifies the full block. | 0.93 |
| `engine.mtp_schedule_drawn` | `true`: a sampled request whose drafts are draws (`engine.mtp_draft` `sampled`) follows the scheduled verify depth at `engine.mtp_schedule_sampled_scale` of the confidence head's acceptance. The head scores the block's most likely tokens, so the scale stands in for a draw's own acceptance. NemoChonk Flash uses acceptance counts from completed passes of the same request, keeping the current draw out of that decision. `false`: such a request verifies its whole block every pass. | `false` |

#### DFlash2 draft model

These controls apply when `engine.dflash_model` is set. The eager engine runs
without a full decode graph on one node; the graph engine is required for
multi-node DFlash2. Options marked eager-only do not tune the graph path.
On the Qwen3.8-Flash-Next family (`qwen4_exp`) the recorded block draft runs
on the graph engine, and the drafter's block confidence feeds the scheduler
settings above. `engine.dflash_model` names it in a template (the
Qwen3.8-27B releases) or `--dflash-model DIR_OR_ID` selects it at boot on a
template that names MTP, for example:
`dgpp-serve --config deploy/cluster_qwen-3.8-flash-next_nvfp4_w1.example.json --dflash-model incoai/Qwen3.8-Flash-Next-DFlash2 --dflash-weights fp8 --draft-head screen --mtp-schedule`
(the drafter replaces the MTP draft, so the template's `mtp_depth`,
`mtp_schedule`, `lookup_draft`, `lookup_tail` and `draft_head` revert to
their defaults unless the command line names them). With `mtp_schedule` true,
the scheduler chooses the verification depth from the drafter's confidence
and the configured cost model. Measure those costs on the selected deployment;
acceptance and throughput depend on its target weights and workload.
Add `--draft-head screen` explicitly to screen DFlash2's proposal head;
target verification keeps the full served head. Flash-Next also uses its
recurrent-state checkpoint/replay path for DFlash2.
Inkling 2 Mini takes a DFlash2 draft the same way, and its templates name
one: `mtp: false` and `dflash_model` in the deployment file, with
`mtp_schedule`, `draft_head` and `dflash_weights` as for the Qwen releases.
Every rank loads its slice of the draft, so the checkpoint has to be on every
node. See the [model card](model_cards/Inkling-2-Mini.md#the-draft-model).
A drafter whose config sets `is_causal` (or `dflash_config.causal`) has
causal block layers: a row reads the block's rows up to its own, as a
decoder reads a sequence. The Qwen families run such a drafter on the same
block forward, and `incoai/Qwen4-35B-A3B-DFlash2` is one. Inkling 2 refuses
a causal drafter at startup.
[Ling 3.3 Flash](model_cards/Ling-3.3-flash.md#speculative-decoding)
uses `engine.dflash_model=inclusionAI/Ling-3.3-flash-dspark` with
`engine.mtp=false` and `engine.dflash_weights=checkpoint`. The separate
BF16 drafter proposes up to five tokens per step.

Ergo takes a DSpark draft through the same key. Its template names
`HawkBearPig/Ergo-dspark-EXL3-4bit-english-code`, a 4-bit EXL3 pack of
Amazon's draft with its own output head over English and code tokens.
`HawkBearPig/Ergo-dspark-EXL3-4bit` is the same pack through Ergo's whole
head, for text in other scripts. A pack is served as stored, so
`dflash_weights` stays `checkpoint`. Amazon's BF16 checkpoint
(`Amazon-FMR/Ergo-dspark`) also loads, with `dflash_weights` as for the Qwen
releases. See [the Ergo notes](ergo_plan.md#15-the-draft-model) and the
[tuning guide](optimizing_performance.md#speculative-decoding) for the
tradeoffs between draft acceptance and generation speed.

| Key | What it controls and what to expect | Default |
|---|---|---|
| `engine.dflash_model` | Draft checkpoint for a Qwen family, Inkling 2 Mini or [Ling 3.3 Flash](model_cards/Ling-3.3-flash.md#speculative-decoding), as a Hugging Face ID or local directory; for example, `z-lab/Qwen3.8-27B-DFlash2`, `z-lab/Qwen3.5-122B-A10B-DFlash`, `incoai/Qwen3.8-Flash-Next-DFlash2` or `incoai/Inkling-2-Mini-DFlash2`. The architecture selects v2 or v1; Inkling 2 takes v2, in place of its bundled draft. Replaces native MTP, so set `mtp: false`. Verifies up to seven proposals per step and needs extra model memory. The v1 drafter still computes its full 16-row block; use BF16 draft weights and keep `mtp_schedule: false`. Multi-node use requires `decode_graph: true`; one node can use either engine. Requests with logprobs, logit bias or a grammar use plain decode. | Empty (off) |
| `engine.dflash_attention_mix` | Qwen hyper-connection targets with DFlash2. Use the learned attention input at layer `t + 1` for tap `t`. Enable only for a draft trained with these features. The default uses the residual mean at layer `t`. See [feature checks](mtp.md#dflash2-feature-checks). | false |
| `engine.dflash_weights` | Draft-matrix storage. `checkpoint` keeps BF16 weights, with lossless packing where supported by `bf16_weights`. `fp8` converts them to FP8 at load time, reducing draft weight reads; some BF16 data remains for context processing. Quantization can change proposals and acceptance, while target verification remains exact. | `checkpoint` |
| `engine.dflash_verify_graph` | Eager engine: replay the multi-request verification batch as a CUDA graph to reduce launch overhead. `false` launches the packed batch directly. A lone request stays on its scalar path. | true |
| `engine.dflash_draft_batch` | Eager engine: propose drafts for active speculative requests together, reusing one read of the draft weights. `false` drafts one request at a time. Batching can improve total throughput. | true |
| `engine.dflash_depth` | Eager engine: maximum drafts verified per step, from 1 to 7; `0` checks the whole block. Lower values shorten each pass but may accept fewer tokens. The graph engine uses the whole block or its scheduled depth instead. | 0 |
| `engine.dflash_batch_rows` | Graph engine: verification-row budget for a batched step, from 0 to 4096. A smaller budget shortens each request's verified prefix when many slots are active, trading tokens per step for shorter steps. Each request also needs its input row. `0` verifies whole blocks. Mutually exclusive with `mtp_schedule`. | 0 |

#### Drafts from request history

Lookup drafting proposes continuations of repeated text in the same
request. Long histories use a per-request index. The engine checks each
candidate against the original token IDs and the main model verifies
every proposed token. See [context lookup](mtp.md#context-lookup).

| Key | What it controls and what to expect | Default |
|---|---|---|
| `engine.lookup_draft` | With native MTP, replace greedy proposals when the thresholds below pass. NemoChonk sampled MTP can replace the whole proposal with a match of at least `lookup_nstrong` tokens. It never uses agreement to select a sampled proposal. Other sampled MTP models keep their normal proposals. With a block drafter, a request decoding alone can use an earlier match of at least `lookup_nstrong` tokens when the entire continuation lies outside the draft's window. The block path ignores `lookup_nmin` and `lookup_agree`. A sampled block request accepts each lookup proposal with the main model's probability for that token. | false |
| `engine.lookup_nmin` | Minimum suffix-match length to consider, from 1 to 64 tokens. Higher values skip short, possibly accidental matches but miss some useful repeats. | 6 tokens |
| `engine.lookup_nstrong` | Match length accepted without agreement from MTP, from 1 to 64 and at least `lookup_nmin`. Higher values demand stronger evidence before replacing drafts outright. | 8 tokens |
| `engine.lookup_agree` | Number of leading proposals that a shorter match must share with MTP, from 0 to 16. Higher values require stronger agreement. `0` disables the shorter-match path. | 2 tokens |
| `engine.lookup_tail` | Extra draft positions beyond the normal MTP block. Useful for long copied spans, but every step pays for the wider computation and fewer requests may fit in a batch. Requires native MTP and a total `mtp_depth + lookup_tail` of at most 5 with the current picker. Incompatible with DFlash2 and scheduled depth. `0` adds no tail. | 0 |

### Extended context

`engine.rope_scaling` is an optional object for Qwen3.8-Flash-Next and
Qwen3.8-27B. It applies **YaRN**, a method for scaling the positional encoding
that tells the model where tokens sit in a sequence. Other families reject
this override, and the checkpoint's own positional encoding must be unscaled.

The new positional limit is `original_max_position_embeddings × factor`.
This does not enlarge the KV pool: `engine.kv_capacity` must also cover the
desired prompt and answer. Scaling changes model computations and can affect
quality; start with the [validated YaRN templates](../deploy/README.md#the-512k-yarn-templates-enginerope_scaling).
Omitting the object leaves the checkpoint's positional encoding unchanged.

| Key | What it controls and what to expect | Default |
|---|---|---|
| `engine.rope_scaling.rope_type` | Scaling method. Only `yarn` is supported. | `yarn` when the object is present |
| `engine.rope_scaling.type` | Alias for `engine.rope_scaling.rope_type`. Accepts `yarn`. | Same as `rope_type` |
| `engine.rope_scaling.factor` | Multiplier for the original context limit, at least 1. For example, 2 doubles the positional ceiling. Larger factors allow longer positions but need quality validation. | Required in this object |
| `engine.rope_scaling.original_max_position_embeddings` | Original context length in tokens; must be positive. Use the model's native limit, not the desired extended length. Both the new ceiling and the scaling curve depend on it. | Required in this object |
| `engine.rope_scaling.beta_fast` | Upper threshold defining which positional frequencies receive scaling. Together with `beta_slow`, changes the transition between retained and scaled frequencies and can affect long-context quality. Must exceed `beta_slow`; retain the validated template value. | 32 |
| `engine.rope_scaling.beta_slow` | Lower threshold of that transition; must be greater than 0 and less than `beta_fast`. Changing it changes positional behavior, not memory capacity. Retain the validated template value. | 1 |
| `engine.rope_scaling.attn_factor` | Positive multiplier on YaRN's positional-rotation magnitude, affecting attention scores and model output. It does not change the context limit. | 1 |
| `engine.rope_scaling.mrope_cache_factor` | Context multiplier used to calculate YaRN's transition band, at least 1. `4` matches the enlarged-cache reference recipe; `1` calculates the band from the native context. This changes positional frequencies, not the allocated KV pool. | 4 |

### Advanced kernel tuning

A **kernel** is a GPU computation. These settings choose how work is carried
out without intentionally changing its values. Retain defaults unless measuring
a specific bottleneck.

| Key | What it controls and what to expect | Default |
|---|---|---|
| `engine.expert_gemm` | Packed int4 expert matrix multiplication during prefill, used by the Qwen AutoRound hybrid and full GLM-5.3. `wide`, `wide3`, `wide4`, `wide4r` and `narrow` choose different GPU tile and staging layouts. They preserve the same results; performance depends on shape. `wide` is the measured default. | `wide` |
| `engine.expert_gemm_prefetch` | How many internal multiplication steps ahead to fetch expert weights and inputs into the GPU cache, from 0 to 16. More lookahead may hide memory waits but can compete for cache space. `0` disables it. Results are unchanged. | 3 |
| `engine.expert_tile_list` | Process only the expert tiles that contain routed work, avoiding empty grid work. Usually reduces wasted computation without changing results; disable for diagnosis. | true |
| `engine.expert_gemm_pair` | Combine the expert gate and up projections into one GPU launch. Reduces launch count without changing results, but measured performance was similar, so it remains off by default. | false |
| `engine.exl3_moe_up_stages` | Maximum pipeline stages in Ergo's EXL3 expert slot kernels for the gate and up projections. Choose 3, 4 or 8. | 8 |
| `engine.exl3_moe_down_stages` | Maximum pipeline stages in Ergo's EXL3 expert slot kernels for the down projection. Choose 3, 4 or 8. | 8 |
| `engine.exl3_moe_wide_min_rows` | Minimum rows in a grouped EXL3 expert segment for Ergo to use a 128-row tile. Accepts 0 through 128. `0` disables wide tiles. Changing the default requires `engine.ergo_activation_gather` to be `true`. | 65 |
| `engine.decode_attention_runs` | How Ergo's decode rows read a long context. A pass carries several rows of a request: the one it emits and the drafts it verifies. `true`: they walk the context's keys together on the tensor cores, so the keys cross the memory bus once a pass, in the 16 full-attention layers and in the draft's five layers. `false`: every row walks them alone. The products are the same and the tensor cores add them in their own order, so a reply can differ where two tokens are nearly tied. A row's result does not depend on the rows beside it, so draft and plain decoding give the same replies either way. Other families refuse `false`. | true |
| `engine.l2_prefetch` | Fetch upcoming layer weights into the GPU's L2 cache before use. Can reduce memory stalls, but competes with other GPU work. `false` disables this prefetcher. All ranks use the same settings. | true |
| `engine.l2_prefetch_form` | How the cache is warmed: `load` reads the bytes, `lines` requests one prefetch per 128-byte cache line, and `touch` touches one line per 64 KiB to prepare memory mappings. These do different amounts of work; compare latency on the actual model. | `load` |
| `engine.l2_prefetch_full_form` | The full-rate window's shape: `16x8` (16 blocks × 8 loads, 512 KB in flight — the DRAM rate at the light form's SM footprint, so the small kernels beside it run unstretched) or `48x4` (768 KB in flight on every SM — a window keeps its bandwidth share beside streaming kernels). Measured per family: DeepSeek-V4.1, Qwen and GLM-5.3-Flash take `16x8`; GLM-5.3 ships `48x4` (+0.3–0.8 % a pass at `16x8`, 2026-10-20). | `16x8` |
| `engine.l2_prefetch_window_mib` | Data budget for a prefetch window, from 1 to 64 MiB. Larger windows fetch more ahead but can displace useful cached data. DeepSeek-V4.1's windows take it since 2026-10-19 (its template pins 18 MiB, the best of 18/12/8/6 at C1). | 12 MiB |
| `engine.l2_prefetch_boundary_window_mib` | Prefetch-window budget beside inter-node communication, from 0 to 64 MiB. `0` uses `l2_prefetch_window_mib`. Larger windows may hide more memory work but compete with communication. | 20 MiB |
| `engine.l2_prefetch_boundary_rate` | Prefetch intensity while overlapping inter-node communication. With the default load layout, `off`, `light`, `medium` and `full` issue 0, 2, 4 and 8 vector loads per thread respectively across 16 blocks. In tests, `light` reached about 80% of the DRAM rate with no measurable effect on concurrent kernels. `full` reached the DRAM rate but extended a concurrent latency chain by about 3%. | `light` |
| `engine.l2_prefetch_ffn_rate` | Override the boundary rate for Ergo's feed-forward router and shared or dense up projection. Choose `off`, `light`, `medium` or `full`. | Inherit `engine.l2_prefetch_boundary_rate` |
| `engine.l2_prefetch_layer_rate` | Prefetch intensity inside attention layers. Choose `off`, `light`, `medium` or `full`. Higher intensity can reduce later waits while slowing the small computations running beside it. | `light` |
| `engine.l2_prefetch_merge` | Combine adjacent prefetch ranges into fewer launches, reducing launch and graph overhead; a hole of up to 2 MiB between two ranges is bridged only when both lie in one allocation (since 2026-10-19: the hole between two allocations is unmapped, and the load-form kernel read it). Disable when comparing prefetch behavior. | true |

## Transport and logging

These settings concern communication between ranks and operational output.
Normal deployments should retain the transport defaults unless measurements
show a problem.

| Key | What it controls and what to expect | Default |
|---|---|---|
| `engine.bulk_pace_gbps` | Sender pacing rate per RDMA queue pair for bulk and prefill traffic, in gigabits/s. Lower rates can reduce network contention but slow transfers. Negative derives a rate from link speed and from whether the nodes sit behind a switch; `0` disables pacing. This is not an API throughput limit. | -1 (automatic) |
| `engine.bulk_inflight` | Maximum bulk-transfer stripes in flight per lane. `-1` uses a segment's share per queue pair: the bulk slots divided by the world size, 8 on four ranks. The bus raises a smaller value to that share, because a stripe's credit returns when its segment ends. Larger values measured the same speed on four ranks. Normally leave automatic. | -1 (automatic) |
| `engine.rendezvous_timeout_ms` | How long ranks may take to join the transport setup. Also controls the separate wait for peer models to load, which allows at least an hour when rank 0 uses the [local n-gram cache](#local-n-gram-tables). Does not extend HTTP request timeouts. | 120000 ms |
| `engine.stats_interval_s` | Seconds between periodic throughput and server-state log lines. Shorter intervals give finer visibility and produce more logs. `0` disables these periodic lines. | 10 seconds |
| `engine.profiling` | Collective profiling. `off` leaves normal logging in place. `timing` logs summaries and sampled timings at INFO. `detailed` also records a flag trace per rank and requires multiple ranks with `engine.collective_transport` set to `flag`. [Detailed traces](experiments/spark-tuning.md#collective-profiling) grow with every collective and can affect timing. | `off` |
| `engine.no_eos` | Ignore the model's end-of-sequence token, which normally finishes an answer. Intended for measurements that need to run to the token budget. Leave false for normal serving so answers can finish naturally. | false |

## Sampling penalties

Check `sampling.defaults` in `/v1/models` for the served values.
Deployment penalties override checkpoint defaults. Process flags override
the deployment, and explicit request fields override both. Omitted or
null request fields inherit the served value. See
[sampling](optimizing_performance.md#sampling) for the effect on output
and [Chat Completions](openai-compatibility.md#chat-completions) for
request options.

| Key | What it controls | Default |
|---|---|---|
| `engine.repetition_penalty` | Multiplicative penalty for tokens already in the context, greater than 0 and at most 100. `1` disables it. | Checkpoint value, otherwise 1 |
| `engine.frequency_penalty` | Subtract this value times a token's context count, from -2 to 2. `0` disables it. | 0 |
| `engine.presence_penalty` | Subtract this value once for any token present in the context, from -2 to 2. `0` disables it. | 0 |

The corresponding process flags are `--repetition-penalty`,
`--frequency-penalty` and `--presence-penalty`. A request can explicitly
set `1`, `0`, `0` in that order to disable deployment penalties.
See the [deployment example](operations.md#sampling-penalty-defaults).

## How settings are resolved

The launcher combines the deployment JSON with site settings and writes
`<log_dir>/cluster.resolved.json`. Each server rank reads this resolved file;
the original deployment file and `.env` are not sent to peers. To inspect it,
run this command from the repository root:

```bash
scripts/dgpp-cluster resolve --config deploy/cluster_glm-5.3-flash_nvfp4-fp8_w4.json
```

Save that output to a file before passing it to `dgpp-serve --config` directly.
The native binary does not load `.env`. Multi-node templates need resolving;
a single-node file can use `world_size: 1` directly, meaning `localhost`.
Unknown keys and invalid types are rejected.

The precedence rules are:

1. Exported site settings override the selected `.env` file.
2. Deployment `http.bind_host` and `http.port` override their site defaults.
   `DGPP_RESIDENT_CACHE_DIR` takes precedence over `paths.resident_cache`.
3. Rank 0's binary flags after `--config` override settings from that file.
   Rank 0 sends effective shared settings to peers before model construction.

Peers use their local settings for initial connection addresses and paths, and
compare a checksum of shared settings to catch disagreements. Defaults are
defined in
[ClusterConfig](../src/serve/cluster_config.hpp), with file-input limits in
[FileInputConfig](../src/serve/file_inputs.hpp) and scheduler defaults in
[prefill_latency.hpp](../src/sched/prefill_latency.hpp). Model-specific startup
checks may further restrict a setting or supply a model default.

### Launcher-generated fields

The following fields belong to resolved JSON. The launcher generates them
from site settings and rejects them in deployment templates. Do not put
credentials in them. They are useful when inspecting a launch or invoking
the native binary directly.

| Key | Source and effect |
|---|---|
| `nodes` | First `world_size` entries of `DGPP_NODES`, in rank order. Rank 0 serves the API and internal coordination listeners. Replaces `world_size`; the two keys cannot coexist. Required by the binary unless using the single-node shorthand. |
| `ssh_user` | `DGPP_SSH_USER`, or the launcher's current login when empty. Used by the launcher to control peers; accepted but ignored by the native binary. |
| `ports.http` | `DGPP_HTTP_PORT`, default 18080. Rank 0's API listener; `http.port` takes precedence. |
| `ports.fabric` | `DGPP_FABRIC_PORT`, default 29970. Rank 0's transport-setup listener. |
| `ports.journal` | `DGPP_JOURNAL_PORT`, default 29971. Rank 0's listener for distributing ordered scheduler work. All three ports use 1–65535; fabric and journal must differ, and all three must differ in a multi-node deployment. |
| `paths.log_dir` | `DGPP_LOG_DIR`, default `~/dgpp/log`, plus a `deployments/ID` suffix. Holds rank 0's log, process record, resolved configuration and collected peer logs. |
| `paths.stage_dir` | `DGPP_STAGE_DIR`, default `/tmp/bus4`, plus the deployment suffix. Holds each peer's staged binary, configuration and logs. |
| `paths.release_dir` | `DGPP_RELEASE_DIR`, default `~/dgpp/releases`, without a deployment suffix. Contains installed `dgpp-VERSION` directories. |
| `node_env` | Site settings plus `DGPP_NODE_OVERRIDES`, one object per rank in node order. Supplies each process's device, cache and diagnostic environment settings. |

Export `DGPP_PRELOAD_THREADS=4` before starting the cluster to preload resident
layers concurrently on each rank. Qwen, Qwen3.5, MiMo, GLM-4, GLM-DSA and
DeepSeek V4/V4.1 support up to 16 workers. Each active worker uses one pinned
staging mirror, which the startup memory plan includes. The default is one
worker. With `engine.bf16_weights` set to `bf12`, GLM-DSA packs and releases
one worker batch at a time. MiMo and GLM-4 keep their existing per-layer
packing during graph preparation.

The following four Qwen startup options are off by default. Set them in
the server environment before launch. Each requires the value `1`.

For single-rank Qwen4 FP8 startups without a resident image, set
`DGPP_QWEN_EXPERT_DIRECT_READ=1` with `DGPP_RESIDENT_CACHE=off` to read routed
expert weights and their F32 scales in aligned chunks of up to 16 MiB. Each
preload worker can issue one read at a time. Unavailable direct reads fall
back to the mapped checkpoint. A warm Linux page cache may
be faster than reading those bytes from disk again.

For single-rank Qwen4 with `engine.dense_weights=fp8` and a resident image,
set `DGPP_QWEN_FP8_HEAD_CACHE=1` in the server environment to cache the
converted FP8 output head and its scales in a checksum-verified sidecar.
The first boot builds the sidecar. Reuse requires the same source path,
device, inode, size, modification and change timestamps, and tensor range.
Keep the checkpoint immutable while loading. When replacing weights in
place, clear the [resident image and its notes](operations.md#the-resident-image-cache)
because the layer cache samples each shard.

Set `DGPP_QWEN_VISION_BATCH_UPLOAD=1` to pack vision weights into one
aligned device allocation and upload them through a reusable pinned host
buffer of up to 32 MiB per rank. This works with the shared Qwen vision
encoder, including Qwen3.5 and multi-rank deployments. By default each
tensor has its own allocation and upload.

Set `DGPP_QWEN_VISION_OVERLAP=1` to load the vision
tower alongside text-layer preload on single-rank Qwen4. This requires
`DGPP_PRELOAD_THREADS` of at least two and a resident image containing
every layer the server will preload. The built-in draft layer is required
only when MTP is enabled. The server waits for both loaders before serving
requests.

The native binary accepts these keys in `node_env`: `DGPP_ROCE_DEVICES`,
`DGPP_ROCE_GID_INDICES`, `DGPP_ROCE_PEER_DEVICES` (as `RANK=DEVICE[@GID][,DEVICE[@GID]]`: the
launcher writes each peer's rank in place of its node name), `HF_HUB_CACHE`, `DGPP_RESIDENT_CACHE_DIR`,
`DGPP_LOG_LEVEL`, `DGPP_MLOCK`, `DGPP_BUS_TIMELINE`, `DGPP_BUS_TIMELINE_DUMP` (a directory: every rank appends its collectives' stamps to `bus_gens_rank<r>.tsv` there, the cross-rank alignment's input), `DGPP_DSV41_DENSE_GEMV`,
`DGPP_DENSE_GEMV_ROWS` and `DGPP_DSV41_EAGER_FOLD`. `DGPP_NO_SWAP` is used
only by the launcher and is not written into the resolved file. The launcher
passes `DGPP_NGRAM_CACHE_DIR` and `DGPP_RESIDENT_CACHE_VERIFY` through each
rank's environment, outside the resolved JSON.

### Applying a changed configuration

`up` refuses to replace an existing deployment unless `--replace` is supplied.
Use an explicit `--config FILE` for deployment-specific commands:
`down` without it stops every recorded running deployment. Cleanup uses recorded
process identities.

During startup, the launcher prints the rank 0 log path and reports elapsed
time and the latest log line every ten seconds until ready. If rank 0 exits,
it reports the exit status and trailing logs within its two-second polling
interval, then cleans up the deployment's peers. See
[operations](operations.md) for start, stop and monitoring procedures.
