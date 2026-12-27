# Getting started

Run setup on the first Spark in your cluster (rank 0).
A supported deployment uses one GB10 per node
on Linux/aarch64; choose a model and node count from the
[supported configurations](../README.md#supported-models-and-configurations).
For the abbreviated command sequence, see the README's [getting started](../README.md#getting-started).

For compilation on an x86 Linux workstation, see [cross-compiling for Spark](cross-compiling.md).

**Before guided or manual setup**, we recommend configuring
[Linux memory compaction](configuration.md#linux-memory-compaction) on
dedicated inference nodes. Apply the policy on rank 0 and every peer.
The setup wizard leaves host settings unchanged.

## Guided setup

From a source checkout, run:

```bash
./scripts/setup.sh
```

The wizard requires Python 3.10+ and uses only its standard library. It offers
the shipped deployment templates by node count, asks for SSH/control addresses,
SSH login, checkpoint and resident-cache directories, HTTP bind address and port, and saves
the selected deployment in `DGPP_CLUSTER_CONFIG` in `.env`.
The addresses can be management IPs, fabric IPs, or a mixture. A separate
management network is optional: rank 0 can have a separate management IP while
peers are addressed solely through their fabric IPs. Choose a rank-0 address
the peers can reach; this can be its fabric IP even when you logged in through
its management IP. See [network layouts](networking.md#ssh-and-control-addresses)
for an example. Single-node deployments need no RoCE settings.
For multiple nodes, it inventories verbs devices, interface addresses, MTUs and
GIDs and asks you to choose corresponding lanes by subnet on each host. The same
interfaces can carry SSH/control traffic and RDMA. For nodes cabled to each
other [without a switch](networking.md#without-a-switch) it reads the device
that leads to each peer from the nodes' host routes and offers it as the
default. Existing
per-node cache overrides are retained. Cabling, switch configuration and actual
RDMA reachability still need your site's knowledge.

Setup checks the compiler, CMake, CUDA toolkit, Python, runtime libraries,
transfer tools, GPU visibility, node addresses, ports, writable cache paths and
free space. Build tools are needed only on rank 0. On Ubuntu/DGX OS it can
install standard packages on all nodes when requested; it never installs a
driver or CUDA toolkit. Use `--install-system-deps` to request package installation
up front. Peers need working SSH access from rank 0 and permission to use `sudo`.
Unattended installation requires passwordless `sudo`; interactive installation
can prompt for its password. SSH host fingerprints and public keys must already
be configured as described in [step 3](#3-set-your-node-addresses-and-ssh-user).
Missing packages and failed checks include recovery instructions.

After prerequisites pass, setup builds the release server with four parallel
jobs, creates/reuses `.venv` and installs the downloader requirements if needed,
downloads the checkpoint on rank 0 and runs the full serving preflight after
preparing the peers. Setup copies weights to separate caches by default.
Pass `--cache-mode shared` to verify a shared Hub cache on each peer in place.
`--jobs N` adjusts build parallelism. If a complete checkpoint already exists
on the head, the default `--model-action auto` reuses it without contacting
Hugging Face. For gated models, pass `--token-file FILE` to setup, export
`HF_TOKEN` or run `.venv/bin/hf auth login` on rank 0. Setup preserves
credentials in the site file without loading or copying them to peers.

No service starts unless you pass `--start`. Setup prints complete `up`, `status`
and `down` commands, including a custom site-file path when used. The final
preflight checks software-visible readiness; startup still validates memory
capacity and actually establishes the fabric. HTTP defaults to all IPv4
interfaces (`0.0.0.0`); choose `127.0.0.1` in the bind-address prompt for
local-only access, or a local LAN address for a single interface. Unattended
setup accepts the same setting with `--http-bind ADDRESS`.

Rerun the same command after fixing a failure: setup preserves existing local
deployment JSONs, unrelated `.env` content and completed downloads/build work.
It updates only selected site settings. An existing deployment's `http.bind_host`
and `http.port` take precedence over site defaults and must be edited in that deployment.
Exported site variables still take precedence; setup asks you to unset one if
it conflicts with a requested change. Use `--env-file FILE` for a separate site
file. Stop deployments using a checkpoint before updating or syncing it.

Common alternatives:

```bash
# See all supported model/node combinations.
./scripts/setup.sh --list-templates

# One Spark, no questions; uses an existing local copy if present.
./scripts/setup.sh --non-interactive \
  --template cluster_qwen-3.8-flash-next_nvfp4_w1.example.json \
  --nodes 127.0.0.1

# Configure a four-node deployment now, without SSH/build/download operations.
./scripts/setup.sh --non-interactive --configure-only \
  --template cluster_glm-5.3-flash_nvfp4-fp8_w4.example.json \
  --nodes "192.0.2.11 192.0.2.12 192.0.2.13 192.0.2.14" --ssh-user USER

# Read-only prerequisite check using the saved selection. No build or weights needed.
./scripts/setup.sh --check

# Offline model preparation: sync an already complete head cache, no Hub/pip calls.
./scripts/setup.sh --non-interactive --model-action sync

# Reuse an existing binary and verify existing checkpoint copies on all nodes.
./scripts/setup.sh --non-interactive --skip-build --model-action verify
```

`--check` also accepts `--template`, `--nodes` and `--config` to inspect a planned
deployment without creating files. It checks prerequisites, not the final server
and checkpoint; use `dgpp-cluster doctor` for that. `--configure-only` similarly
does not claim readiness. Neither mode installs packages or starts services.
Without a terminal, setup never prompts: supply flags or saved settings.
Multi-node unattended runs use existing RoCE settings, or the engine's automatic
selection when unset; inspect the printed inventory and set explicit site/per-node
overrides on hosts with multiple fabrics. Setup does not test cabling. For nodes
cabled to each other without a switch it prints the per-node settings that their
host routes imply, and only an interactive run saves them.

`sync` and `verify` avoid Hugging Face, but an offline build also needs system
packages and PCRE2 already available. Use
`--cmake-arg=-DFETCHCONTENT_SOURCE_DIR_PCRE2=/path/to/pcre2-10.45` for prefetched
PCRE2, or `--skip-build` with an existing server. `CUDACXX`, `CUDAToolkit_ROOT`
and `DGPP_BUILD_DIR` are respected. After changing a cached compiler selection,
pass `--cmake-arg=--fresh`. See [offline preparation](#offline-preparation) for
provisioning a fully disconnected head.

The numbered steps below document the same workflow for manual preparation
and troubleshooting.

## 1. Install the dependencies

1. Choose a rank-0 machine with working DNS and outbound access to GitHub,
   your OS package repositories, PyPI and Hugging Face (including its download
   hosts). Peers need cluster access; they do not fetch models from the Hub.
   Check the chosen head before installing anything:

   ```bash
   ip route
   getent hosts github.com pypi.org huggingface.co
   curl --fail --head --location --connect-timeout 10 https://huggingface.co
   ```

   A RoCE address does not imply internet access. Fix DNS/routing with your
   administrator if these fail, or use the [offline preparation](#offline-preparation)
   below. Success here does not test every download endpoint.

2. On **every node**, check `nvidia-smi` works. Use the NVIDIA driver supplied
   with your DGX OS installation. For source builds, peers need compatible CUDA
   13 cudart and cuBLASLt runtime libraries, but do not need `nvcc` or a compiler.
   Keep OS and runtime versions compatible across nodes.

3. On **every node**, install the runtime and transfer tools:

   ```bash
   sudo apt-get update
   sudo apt-get install python3 rdma-core libssl3t64 libibverbs1 ibverbs-providers \
     libnl-3-200 libnl-route-3-200 libstdc++6 openssh-client openssh-server \
     rsync curl jq zstd iproute2 libavformat60 libavcodec60 libswscale7
   ```

4. On **rank 0 only**, install build and downloader tools:

   ```bash
   sudo apt-get install git build-essential cmake pkg-config python3-venv \
     libssl-dev libibverbs-dev poppler-utils libavformat-dev libavcodec-dev libswscale-dev
   ```

   PDF file inputs use `pdftotext` from `poppler-utils` on rank 0.
   Native MP4/WebM decoding uses the FFmpeg libraries above.
   `-DDGPP_ENABLE_VIDEO=OFF` builds without that dependency and advertises no
   video modality. String constraints use PCRE2: CMake uses an installed development package when
   available, otherwise downloads and builds the pinned static library.
   For an offline build, prefetch PCRE2 10.45 and set
   `-DFETCHCONTENT_SOURCE_DIR_PCRE2=/path/to/pcre2-10.45` during configuration.

   Check the CUDA 13 compiler with `nvcc --version`. If that command is missing,
   try `/usr/local/cuda/bin/nvcc --version`: the toolkit may already be installed
   outside your shell's `PATH`. See [build setup](#5-build-the-server-on-rank-0)
   for selecting it. Install the CUDA 13 toolkit through your DGX OS setup only
   if no suitable installation exists. Ninja is not required by these commands.

5. Check `cmake --version` is at least 3.25 and `python3 --version` is at least
   3.10. GCC 13, CMake 3.28.3 and CUDA 13.0.88 on Ubuntu 24.04 are the tested
   baseline.

6. On rank 0, clone the repository if you have not already done so:

   ```bash
   git clone https://github.com/HawkBearPig/dgpp.git
   cd dgpp
   ```

   Run the remaining commands from this directory in the same shell.

Keep libibverbs installed even for one node: the current server links it.
Multi-node production uses it for RoCE communication. Turning
`DGPP_ENABLE_IBV` off omits the server; it is not a single-node build option.
`rsync` is required on both ends of checkpoint transfers.

On a dedicated Spark, check `sysctl -n vm.compaction_proactiveness`.
The recommended value is `0`. Follow the [installation steps](configuration.md#install-and-verify)
to keep it across reboots.

## 2. Copy a deployment template

1. Run **one** assignment matching your hardware. `CONFIG` is just a shell
   variable for the filename; each command below still passes `--config` explicitly.

   ```bash
   # One Spark: Qwen NVFP4 with FP8 dense projections.
   CONFIG=deploy/cluster_qwen-3.8-flash-next_nvfp4_w1.json
   ```

   ```bash
   # Two Sparks: Qwen NVFP4 with its n-gram table mapped from NVMe.
   CONFIG=deploy/cluster_qwen-3.8-flash-next_nvfp4_w2.json
   ```

   ```bash
   # Four Sparks: GLM-5.3-Flash hybrid NVFP4/FP8.
   CONFIG=deploy/cluster_glm-5.3-flash_nvfp4-fp8_w4.json
   ```

2. Copy the matching template without replacing an existing local file:

   ```bash
   test -f "$CONFIG" || cp "${CONFIG%.json}.example.json" "$CONFIG"
   ```

3. Open the file named by `CONFIG`. Confirm `model` and `world_size` match your
   choice. Leave the engine settings unchanged for the first run. In a new
   terminal, set `CONFIG` again or pass the full filename to `--config`.

Names carry the model, the checkpoint quant and the world size — one template
per combination, each with MTP on and the slot count and cache budget that
measured best. The other shapes (plain decode with `--no-mtp`, another draft
depth, slot count or cache budget) are boot knobs; see
[deployment templates](../deploy/README.md) for the list and the knobs that
reproduce every retired variant.

The long-context templates carry an `nvme_cache` block, off. Turning it on
keeps the prefix entries memory evicts on each node's local NVMe, so a
document pushed out of the cache comes back from disk instead of being
recomputed. Read [the cold tier](nvme-cache.md) before sizing
`capacity_gib`. To retain an existing compatible cache when upgrading the
server, set `nvme_cache.reuse_binding` to its previous binding as described
in [reuse across upgrades](nvme-cache.md#across-restarts).

## 3. Set your node addresses and SSH user

1. Create the site file if it does not already exist:

   ```bash
   test -f .env || cp .env.example .env
   ```

2. Open `.env`. For **one Spark**, set `DGPP_NODES="127.0.0.1"`.
   For **multiple Sparks**, replace the example addresses with your machines'
   SSH/control addresses, separated by spaces. Management IPs, fabric IPs and
   mixtures are supported, including a separate management IP only on rank 0
   and fabric-only addresses on the peers. Put the machine running these
   commands first. Rank 0 must reach each peer over SSH, and every peer must be
   able to reach the first address for TCP coordination. If peers cannot reach
   rank 0's management IP, use its fabric IP as the first entry. The address you
   use to log into rank 0 can remain its separate management IP.
3. Set `DGPP_SSH_USER` to the login used on the other nodes. That account needs
   write access to its cache and staging directories.
4. From **rank 0**, connect to each peer with `ssh USER@PEER_ADDRESS hostname`.
   Replace the placeholders with your chosen account and peer address. Compare
   the displayed host-key fingerprint against a trusted console or your
   administrator before accepting it. On the peer's console,
   `ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub` prints its Ed25519 fingerprint.
   An SSH connection in the other direction does not establish this trust.
5. If rank 0 has no suitable SSH key, create one with `ssh-keygen -t ed25519`.
   Do not overwrite an existing key. For a passphrase-protected key, load it into
   your SSH agent with `ssh-add /path/to/private_key` before running the scripts.
   If no agent is running, start one with `eval "$(ssh-agent -s)"` first.
   Install **only the public key** on each peer:

   ```bash
   ssh-copy-id -i /path/to/key.pub USER@PEER_ADDRESS
   ssh -o BatchMode=yes -o ConnectTimeout=5 USER@PEER_ADDRESS hostname
   ```

   Repeat the batch-mode check for every peer. `Host key verification failed`
   means trust is missing or changed; verify the host's identity before updating
   known hosts. `Permission denied (publickey)` means the user/key or agent setup
   is wrong. A timeout or refused connection means routing or the peer's SSH
   server needs attention. Do not disable host-key checking to bypass an error.

Keep any existing credentials in `.env`. Do not run `source .env`: scripts
read the allowed settings as data, without executing shell expressions.
The first `world_size` entries in `DGPP_NODES` participate in the deployment.

## 4. Discover the RoCE devices (multiple nodes only)

1. Run:

   ```bash
   python3 scripts/discover_roce.py --config "$CONFIG"
   ```

2. Read the device-to-interface mapping, IP addresses, MTUs and GID indices for
   each node. DGX Spark verbs names may look like `rocep1s0f0` and
   `roceP2p1s0f0`; copy your discovered names, not these examples.
3. Read the configured or automatic **deployment lane order** above the inventory.
   This shows which devices serving would select, not which cables reach peers.
   Copy candidate `DGPP_ROCE_DEVICES` and, where provided, `DGPP_ROCE_GID_INDICES`
   into `.env` only after identifying the intended fabric. Choose one or two
   locally eligible devices; an IP or active port alone does not prove connectivity.
4. Match the **subnet order** across nodes. Lane 0 on each node must reach
   the other nodes' lane 0, and likewise for lane 1. Use the printed
   `DGPP_NODE_OVERRIDES` when device names or GID indices differ.
5. Nodes cabled to each other without a switch each name the device for the
   peers behind their other port. Discovery prints those
   `DGPP_ROCE_PEER_DEVICES` entries from the nodes' host routes. Such a
   deployment takes one lane, except that four nodes in a ring can keep
   [both](networking.md#a-ring-of-four-on-both-lanes). See
   [without a switch](networking.md#without-a-switch).

Discovery does not change networking or test RDMA traffic. Failed nodes are
reported individually; other inventories are retained and the command exits
nonzero. Fix SSH access and rerun, or omit `--config` to inspect only the local
host (without deployment settings). `--json` returns `inventories`, `selections`
and `errors` objects keyed by node address; failed nodes appear in `errors`, not
as empty inventories. If no locally eligible device appears, check cabling,
interface IP assignments and the RDMA driver. If more
than two appear, select the pair connected to the intended fabric. With these
settings omitted, serving auto-selects active Ethernet RDMA devices; explicit
selection avoids choosing an unintended network.

## 5. Build the server on rank 0

```bash
cmake --preset release
cmake --build --preset release -j 4
```

This creates `build-release/dgpp-serve` with `-O3` optimization and no debug
symbols. The launcher copies it to peers; their CUDA and verbs runtime
libraries must already be installed. Leave `DGPP_BUILD_DIR` unset unless you
use a custom build directory. The separate `ci` preset retains debug symbols
in `build-ci/` for [testing](testing.md); deploy that build explicitly with
`--bin build-ci/dgpp-serve` when diagnosing a problem.

The `release` and `spark-cross` presets leave microbenchmarks out of the build
configuration. To build them, configure with `-DDGPP_BUILD_BENCHMARKS=ON` and
select the desired target; see [benchmark build instructions](benchmarking.md#build).

CMake searches `PATH` and the conventional `/usr/local/cuda/bin` location.
For a different installation, or after a failed configure, select the compiler
explicitly and clear the old configure cache:

```bash
CUDACXX=/path/to/cuda/bin/nvcc cmake --fresh --preset release
cmake --build --preset release -j 4
```

Replace the path with your CUDA 13 installation. `--fresh` resets CMake's
configuration, not your source or model cache.

To use GCC 15, select it for both C++ and CUDA host compilation in a
separate build directory. This leaves the GCC 13 baseline build available:

```bash
CC=gcc-15 CXX=g++-15 CUDAHOSTCXX=g++-15 \
  cmake --preset ci -B build-ci-gcc15
cmake --build build-ci-gcc15 -j 4 --target dgpp_serve_app
```

Install the chosen compiler first and use a CUDA toolkit that supports
that host compiler. Use a new build directory when changing compilers;
an existing CMake cache retains its compiler selection. The test targets
and commands in [testing](testing.md) also apply to this build directory.

## 6. Prepare the checkpoint on all nodes

Before downloading, check storage on **every node**, for example
`df -h "$HOME/.cache"` and `ssh USER@PEER_ADDRESS 'df -h "$HOME/.cache"'`.
If that directory does not exist, check its existing parent; if you selected
different cache paths in `.env`, check those disks instead.
The default GLM-5.3-Flash checkpoint has about **181.7 GiB of weights**.
With separate caches, budget roughly **250 GiB per node** for this checkpoint,
one four-rank resident image and transfer headroom. A shared cache needs space
for the checkpoint once, plus local storage on each node for its resident image.
Other models, revisions and resident-cache variants need their own budget.
`doctor` reports free space and writability, but does not calculate the combined
future download/resident-cache footprint. Existing model files still occupy disk.

Only rank 0 downloads from Hugging Face. The default cache on each node is
`~/.cache/huggingface/hub`. For a shared filesystem such as NFS, mount it on
every node and point `HF_HUB_CACHE` at the same Hub directory. Keep credentials
in the local Hugging Face home and resident images on each node's local disk.
For example, a site with the share mounted at `/mnt/models` can put these
settings in `.env`.

```dotenv
HF_HUB_CACHE="/mnt/models/huggingface/hub"
DGPP_HF_CACHE_MODE="shared"
DGPP_RESIDENT_CACHE_DIR="~/.cache/dgpp/resident"
DGPP_NGRAM_CACHE_DIR="~/.cache/dgpp/ngram"
```

Point the last two directories at local NVMe on every node. The optional
[n-gram cache](configuration.md#local-n-gram-tables) copies each rank's
DeepSeek Engram or Qwen n-gram rows on first use. You can also save its
location with `scripts/setup.sh --ngram-cache-dir '~/.cache/dgpp/ngram'`.

Choose `--cache-mode shared` for one invocation or save it with
`scripts/setup.sh --cache-mode shared` during setup. In shared mode, peers
verify the active revision, metadata and shard lengths over SSH. A missing
or mismatched snapshot stops the command. Check the mount and cache paths
on that node. Different mount paths work with per-node cache overrides.

The default `--cache-mode separate` is for independent caches. The downloader
transfers the selected snapshot and its referenced blobs over rsync/SSH,
checks matching files by checksum and preserves unrelated revisions.
Rerun the command to resume a transfer. Each separate cache needs space
for a full checkpoint and temporary files.

If setup has already prepared `.venv`, reuse it. Otherwise, install the
downloader on rank 0 once.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-download.txt
```

Run the downloader from the repository root. Calling the virtual environment's
Python directly works in a fresh shell without activation.

```bash
.venv/bin/python scripts/download_model.py --config "$CONFIG"
```

To download a model without a deployment, use `--model ORG/NAME` in place
of `--config "$CONFIG"`. This uses the configured Hub directory and skips SSH.

To leave room for other connections on a 100 Mbps internet link, try an
80 Mbps cap (10 MB/s) on Hugging Face downloads.

```bash
.venv/bin/python scripts/download_model.py --config "$CONFIG" --limit-mbps 80
```

Set `DGPP_HF_LIMIT_MBPS=80` in `.env` to use that cap on future downloads,
including those started by `scripts/setup.sh`. The flag overrides the setting.
Use `--limit-mbps 0` for one unlimited run. Downloads are unlimited by default.

The cap applies to file data across all workers in one invocation, including
drafts and other companion repositories. Leave headroom for protocol overhead
and short bursts from network buffering. Peer rsync transfers run at their
usual speed. Capped downloads use the Hub's HTTP client, which supports
individual files up to 50 GB. The total checkpoint can be larger.

DeepSeek-V4.1-Flash-1214 also needs an
[Engram file generated from its tokenizer](model_cards/DeepSeek-V4.1-Flash-1214.md#prepare-the-checkpoint).
Prepare it once in the active snapshot before serving.
For [Avifenesh EXL3 2.8 bpw](model_cards/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw.md#prepare-the-checkpoint),
the deployment downloader also fetches the two Engram shards from the
1214 base release. Generate the file in that base snapshot.

For a gated or private model, use a read token from an account with access
to the repository. For example, if rank 0 has a local `.hf_token` file
containing only the token, run

```bash
chmod 600 .hf_token
.venv/bin/python scripts/download_model.py --model ORG/NAME --token-file .hf_token
```

`--token-file` also works with `--config` and `scripts/setup.sh`. It takes
precedence over the exported `HF_TOKEN` and saved login for this invocation,
including any auxiliary n-gram table. Without the flag, the Hub client uses
its usual authentication settings. Keep the file off the shared mount.
Only rank 0 reads it. The downloader skips it during offline operations.

If the checkpoint is already on rank 0, `--sync-only` skips the Hub.
It checks the peers in shared mode and copies to peers in separate mode.

```bash
python3 scripts/download_model.py --config "$CONFIG" --sync-only
```

Check the active snapshot on every node without modifying files:

```bash
python3 scripts/download_model.py --config "$CONFIG" --verify-only
```

Use `--local-only` to verify or download on rank 0 without contacting peers.
For a pinned revision, use `--revision COMMIT --activate` with the download
command. Stop deployments using the checkpoint before changing it. Structural
verification checks metadata and shard lengths. Transfers between separate
caches also check file contents with rsync.

### Offline preparation

The quickstart assumes an internet-connected head. For a disconnected head,
first provision compatible system packages, drivers and CUDA through your
site's offline package process; a Git bundle and Python wheels do not replace
those dependencies.

1. On a connected machine, clone the source and create a transferable bundle:

   ```bash
   git clone https://github.com/HawkBearPig/dgpp.git dgpp-source
   git -C dgpp-source bundle create dgpp.bundle --all
   ```

2. On a connected Linux/aarch64 machine with the same Python version as rank 0,
   download Python packages without installing them:

   ```bash
   python3 -m pip download -r dgpp-source/requirements-download.txt -d dgpp-wheels
   ```

3. Transfer `dgpp-source/dgpp.bundle` and `dgpp-wheels/` to the disconnected head
   with SCP or your site's approved transfer method. In the receiving directory:

   ```bash
   git clone dgpp.bundle dgpp
   cd dgpp
   python3 -m venv .venv
   . .venv/bin/activate
   python -m pip install --no-index --find-links ../dgpp-wheels -r requirements-download.txt
   ```

4. Follow the configuration and build steps above. If the full checkpoint is
   already cached on the head, `python3 scripts/download_model.py --config "$CONFIG" --sync-only`
   prepares the peers without Hub access. `--sync-only` and `--verify-only` use the
   standard library and do not require the downloader's Python packages.
   For an empty cache, download on a connected machine first, then transfer the
   selected `models--ORG--NAME` cache directory to the head, preserving its
   `snapshots/`, referenced `blobs/`, `refs/` and relative symlinks. Do not copy
   HF credentials. Verify it with `--verify-only --local-only` before syncing.

## 7. Check the deployment and start it

```bash
python3 scripts/dgpp-cluster doctor --config "$CONFIG"
python3 scripts/dgpp-cluster up --config "$CONFIG"
```

Fix any failed preflight checks before starting. `doctor` checks GPU/platform,
libraries, cache files, writable paths, ports and RoCE selection without
starting ranks. Add `--local-only` to check rank 0 without SSH. It does not
prove end-to-end RDMA connectivity; startup checks the model's memory plan.

Wait for `READY`. A cold load takes longer than a resident-cache boot.
The launcher prints rank 0's log path and a progress update every ten seconds
while waiting. If rank 0 exits, it shows the exit status and trailing log
lines immediately instead of waiting for the readiness timeout.
HTTP defaults to `0.0.0.0:18080` (all IPv4 interfaces). To change it, use the
setup bind-address prompt, `--http-bind`, or add or edit the deployment's
`http` object, for example `"http": {"bind_host": "127.0.0.1", "port": 18081}`.
The server has no TLS or authentication; see [networking](networking.md#http-exposure).

## 8. Send a request, then stop

1. On rank 0, check the endpoint and ask a question. The short example requests
   low reasoning effort because `max_tokens` includes reasoning tokens; without
   it, the model may reach the limit before producing answer content.

   ```bash
   curl --fail http://127.0.0.1:18080/v1/models
   MODEL=$(curl --fail -s http://127.0.0.1:18080/v1/models | jq -r '.data[0].id')
   jq -n --arg model "$MODEL" \
     '{model:$model,max_tokens:160,reasoning_effort:"low",messages:[{role:"user",content:"Name three primary colors."}]}' \
     | curl --fail http://127.0.0.1:18080/v1/chat/completions \
       -H 'Content-Type: application/json' --data-binary @-
   ```

2. With the server running, use the [tuning guide](optimizing_performance.md)
   to check the active settings and see how client and deployment options
   affect your workload.

3. Inspect or stop the deployment with the same config:

   ```bash
   python3 scripts/dgpp-cluster status --config "$CONFIG"
   python3 scripts/dgpp-cluster down --config "$CONFIG"
   ```

Use the URL printed at startup if you changed the HTTP port or bind address.
With the default bind address, another machine can use `http://HEAD_ADDRESS:18080`.
For a deployment bound to localhost, run
`ssh -N -L 18080:127.0.0.1:18080 USER@HEAD_ADDRESS` on that machine, then
use its localhost endpoint. Shared access needs an authenticated TLS proxy;
see [networking](networking.md).

To find logs, run `python3 scripts/dgpp-cluster paths --config "$CONFIG"`.
Use the same config path and any `--log-dir` override for start, status and stop;
`down` and `status` without `--config` cover every recorded deployment.
`up` refuses an already running deployment; `up --replace` explicitly stops it
first. Stop processes created by an older launcher with that launcher before
upgrading—the current launcher does not adopt unrecorded processes.

## Optional development and evaluation tools

These are not needed to serve a model:

| Task | Additional setup |
|---|---|
| Host/Python tests | Build the test targets, then select the `host`/`python` CTest labels; see [testing](testing.md). `ci-local.sh` also runs GPU/RDMA suites, so use idle test hardware. |
| Tokenizer/template goldens and token-ID preparation | Install `requirements-tools.txt` in a venv. PyTorch reference modes need a compatible PyTorch installation separately. |
| Evaluation datasets | Run `python3 scripts/prepare_data.py download`. Token fixtures: `python3 scripts/prepare_data.py tokens --config "$CONFIG" --text /path/to/long-prompt.txt`. |
| HumanEval | Use an isolated evaluation environment and explicitly pass `--allow-code-execution`. Generated Python runs without a security sandbox. |
| Profiling | Install Nsight Systems (`nsys`). |
| Formatting | Install clang-format to enable the CMake formatting targets. |
| Release packaging | `tar`, `zstd`, `sha256sum`, Git and the CUDA toolkit on the packaging host. The package bundles cudart/cuBLASLt; peers still need the driver, verbs providers, libnl, OpenSSL libcrypto, libstdc++ and glibc. |
