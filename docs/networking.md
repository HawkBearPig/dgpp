# Network and cache configuration

## SSH and control addresses

`DGPP_NODES` identifies hosts for SSH and TCP coordination, in rank order.
These addresses may be management IPs, fabric IPs, or a mixture. SSH/control
traffic and RDMA can share the same interfaces; a separate management network
is optional. The address list and RoCE device/GID selection configure those
roles independently.

Rank 0 runs locally and must reach every peer's listed address over SSH using
`DGPP_SSH_USER` without an interactive prompt. Peers must resolve and reach
rank 0's listed address for TCP coordination. The addresses can be on different
subnets when routing provides that connectivity.

A supported layout has a separate management IP only on rank 0, with nodes
1, 2 and 3 addressed solely by their fabric IPs. For example, suppose rank 0's
operator-facing management IP is `192.0.2.10` and the four nodes' fabric IPs
are `198.51.100.11` through `198.51.100.14` (illustrative addresses):

```dotenv
DGPP_NODES="198.51.100.11 198.51.100.12 198.51.100.13 198.51.100.14"
```

You can log into rank 0 at `192.0.2.10` and run setup there. Peers use its
fabric address, `198.51.100.11`, for coordination; rank 0 uses each peer's
fabric address for SSH, discovery, binary staging and checkpoint transfers.
Rank 0's separate management connection can provide internet access for
downloads; peers receive their checkpoints from rank 0.

Alternatively, put rank 0's management address first if every peer can reach
it, while keeping the peers' fabric addresses in the remaining entries.
Setup accepts either layout. The choice depends on actual routing, not on
whether an address is labelled management or fabric. Select RoCE devices and
GIDs afterward, including the interfaces carrying these addresses when desired.

Keep fabric/journal TCP ports restricted to cluster members. The defaults
are 29970 and 29971; set them in `.env`. These internal protocols have no
authentication and must not be exposed to an untrusted network.

## RoCE lanes

For multi-node runs, set `DGPP_ROCE_DEVICES` to a space-separated ordered
list of local verbs devices. Discover the actual names on your machines:

```bash
python3 scripts/discover_roce.py --config "$CONFIG"
```

Set `CONFIG` to your deployment filename. Run this on rank 0 after setting
node addresses and SSH access. Without
`--config`, it inspects only the local machine. It prints the verbs-to-Linux
interface mapping, addresses, MTUs, locally eligible GID indices, and candidate `.env`
settings without changing files or networking. On Spark, names can look like
`"rocep1s0f0 roceP2p1s0f0"`; use the discovered values for your hardware.
Match corresponding lanes by subnet before copying the suggestions. If
several GIDs or more than two devices are locally eligible, choose the intended fabric.

The deployment lane order shows the configured device order (including
per-node overrides), or the automatic selection when none is configured.
It does not identify a proven "primary" fabric: an active device with an IP
may still be disconnected from the other ranks. Failed SSH probes leave their
node inventory unknown; discovery prints the other results and exits nonzero.
`--json` returns separate `inventories`, `selections` and `errors` objects keyed
by host, rather than treating an unreachable node as a host with no devices.

If `DGPP_ROCE_DEVICES` is omitted,
DGPP discovers active Ethernet RDMA devices and sorts their names. Explicit
selection is preferable on hosts with several fabrics. The native transport
uses port 1 of each selected device; multi-port HCA selection is not supported.

Use one or two lanes, with the same count and corresponding network order on each rank. Device
names need not match between hosts. Without explicit GID indices, the verbs
layer selects a non-link-local RoCE-v2 GID. `DGPP_ROCE_GID_INDICES="3 3"`
pins one index per explicitly named device. Check link state, IP/GID
assignment, routing and consistent MTU on the selected network interfaces.
Discovery does not prove that corresponding lanes can exchange RDMA traffic.

A DGX Spark's one ConnectX-7 port appears as two verbs devices, one per
PCIe function (`rocep1s0f0` and `roceP2p1s0f0` here), each behind its own
x4 link, and both carry traffic over the one cable. Name both as lanes:
the bus stripes its bulk class (the prefill boundary folds) across the
lanes, keeps the decode-class messages on the first, and derives each
queue pair's pace from the port rate over all inbound queue pairs, so the
port's cap is unchanged while the host-side link doubles. Measured on
DeepSeek-V4.1-Flash-1017 on four nodes (2026-10-18, the same binary):
cold prefill 0.514 / 1.572 / 4.715 / 17.916 s at 512 / 2K / 8K / 32K
tokens with both functions against 0.523 / 1.619 / 5.152 / 19.591 on one
(−8.5 % at 8K and 32K), decode unchanged. Give the second function an
address on its own subnet on every node and pin a GID index per device.

Read-only starting points are `rdma link`, `ip -br address`, `ip link`, and
`scripts/dgpp-cluster doctor --config "$CONFIG"`.
Only run the fabric probes on an idle test allocation;
they open QPs, use GPU memory and generate traffic.

## Without a switch

A DGX Spark has two QSFP ports, so Sparks can be cabled straight to each
other: four in a chain take three cables and no switch. Two nodes joined by
one cable need nothing on this page, because one device reaches the only
peer. From three nodes up, a node has a different neighbour on each port, and
no single device reaches all of its peers. `DGPP_ROCE_PEER_DEVICES` tells
such a node which device leads to which peer.

Set it per node, inside `DGPP_NODE_OVERRIDES`. Each entry is
`NODE=DEVICE[@GID]`: the other node as `DGPP_NODES` names it, the local
verbs device that leads to it and, if you need to pin it, the RoCE-v2 GID
index on that device. Peers that are not listed use the lane device. With two
lanes an entry names a device for each, in lane order:
`NODE=DEVICE[@GID],DEVICE[@GID]`. The layouts below take one lane, because
they use the second PCIe function of each port for forwarding.
[A ring of four](#a-ring-of-four-on-both-lanes) can keep both.

Four nodes cabled as a chain `a - b - c - d`, each node's second port to the
next node's first. The end nodes have one cable and need no entry. Each
middle node takes the port that leads to two of its peers as its lane device
and names the other port for the third:

```dotenv
DGPP_NODES="a b c d"
DGPP_NODE_OVERRIDES='{"a":{"DGPP_ROCE_DEVICES":"rocep1s0f1"},"b":{"DGPP_ROCE_DEVICES":"rocep1s0f1","DGPP_ROCE_PEER_DEVICES":"a=rocep1s0f0"},"c":{"DGPP_ROCE_DEVICES":"rocep1s0f0","DGPP_ROCE_PEER_DEVICES":"d=rocep1s0f1"},"d":{"DGPP_ROCE_DEVICES":"rocep1s0f0"}}'
```

A fourth cable from `d` back to `a` closes the ring `a - b - c - d - a`.
Every node then reaches its two neighbours directly, and each of the two
pairs that are not neighbours goes through one node: `a` and `c` through
`b`, and `b` and `d` through `c`. A queue pair sends and receives on one
port, so a pair takes the same route in both directions. `b` and `c` keep
the entries they have in the chain, and `a` and `d` get one each:

```dotenv
DGPP_NODE_OVERRIDES='{"a":{"DGPP_ROCE_DEVICES":"rocep1s0f1","DGPP_ROCE_PEER_DEVICES":"d=rocep1s0f0"},"b":{"DGPP_ROCE_DEVICES":"rocep1s0f1","DGPP_ROCE_PEER_DEVICES":"a=rocep1s0f0"},"c":{"DGPP_ROCE_DEVICES":"rocep1s0f0","DGPP_ROCE_PEER_DEVICES":"d=rocep1s0f1"},"d":{"DGPP_ROCE_DEVICES":"rocep1s0f0","DGPP_ROCE_PEER_DEVICES":"a=rocep1s0f1"}}'
```

The launcher turns the node names into ranks and leaves out entries for
nodes that are not in the deployment, so one `.env` serves deployments of
different sizes. `scripts/dgpp-cluster doctor --config "$CONFIG"` checks
these devices the way it checks lane devices, and each rank logs the device
it uses for a listed peer when the bus starts.

The setting only chooses devices. The cabling still has to get a RoCE frame
between two nodes that share no cable, through the node in between, and IP
routing does not do that: a card with RoCE enabled takes a RoCE frame
addressed to its own MAC as its own traffic and drops it. A ConnectX-7 can
forward between its two ports in hardware instead, which keeps every pair of
nodes on hardware RDMA. On DGX Sparks:

- Give the cable ports addresses in one subnet, with a host route and a
  permanent neighbour entry for each peer, so that a frame for a node further
  along the chain carries that node's own MAC address.
- On each node that others pass through (`b` and `c` above, in the chain and
  in the ring), forward those frames through the second PCIe function of the
  ports. Disable RoCE on it (`devlink dev param set pci/0002:01:00.0
  name enable_roce value false cmode driverinit`, then `devlink dev reload`),
  register the far nodes' MAC addresses on it (`bridge fdb add MAC dev
  enP2p1s0f0np0 self permanent`) and redirect them to the other port with an
  offloaded rule (`tc filter add dev enP2p1s0f0np0 ingress protocol all flower
  skip_sw dst_mac MAC action mirred egress redirect dev enP2p1s0f1np1`). The
  card then forwards them without the kernel seeing them. The first function
  keeps RoCE for the node's own queue pairs, which is why the second function
  cannot also be a lane.
- Raise the second function's `hairpin_queue_size` to 8192 and
  `hairpin_num_queues` to 16 (both `devlink` parameters), so that bursts from
  several senders queue in the card instead of being dropped.

On four Sparks cabled this way a 4 KiB `ibv_rc_pingpong` round trip takes
5.7 µs between neighbours, 8.2 µs across one middle node and 10.6 µs across
two, and `ib_send_bw` carries 109 Gb/s on every route. The ring has no route
across two nodes, and its forwarding nodes pass half as many frames.

With the host routes in place, discovery and guided setup read the layout
from them. A host route through a port names a peer that port leads to, so
`scripts/discover_roce.py --config "$CONFIG"` prints the
`DGPP_NODE_OVERRIDES` that match the cabling, and `scripts/setup.sh` offers
the same values as the defaults of its RoCE prompts. Each node takes the
device most of its peers sit behind as its lane. A cable port that already
has an address carries two GIDs once it gets the one for these routes. Name
the new address as the routes' source (`ip route replace PEER/32 dev PORT
src ADDRESS`) and discovery picks its GID. Without a source it leaves both
candidates to you.

The bus paces bulk traffic for this layout on its own. Behind a switch it
divides the port rate over the queue pairs that send into a port. Here a
node sends from both of its ports at once and one PCIe function carries a
port's RDMA traffic, so the queue pairs sharing the busiest cable divide one
function's share of the port rate. An end node of a chain of four has all
three peers behind one port, which gives 28.3 Gb/s a queue pair, the share
with two lanes behind a switch. On a ring of four or five, use the shortest
route in both directions for each pair. Each port then serves at most two
peers, but a cable can carry two forwarded pairs alongside its adjacent
pair. That gives three queue pairs per direction on the busiest cable of a
four-node ring and on every cable of a five-node ring, again 28.3 Gb/s per
queue pair. On a chain of five the busiest cable carries six pairs per
direction, giving 14.2 Gb/s. Every rank sees the same peer counts in the
rendezvous table, so all of them pace the same way without a setting of their own.
`engine.bulk_pace_gbps` overrides the derived rate as it does behind a
switch.

Chains and rings of four and five Sparks have run. To close a five-Spark
chain into a ring, connect the two ends and update the routes and forwarding
rules so that each card forwards between its two neighbours. The derived
pace doubles from 14.2 to 28.3 Gb/s. The [five-node ring test](https://github.com/HawkBearPig/dgpp/issues/232)
saw few RoCE retransmits even with 4096-token prefill chunks. Three Sparks
cabled in a triangle have a cable for every pair and need the setting but no
forwarding. Nobody has run that yet.

### A ring of four on both lanes

`scripts/ring4_fabric.py` sets up the forwarding for four Sparks cabled
`0 - 1 - 2 - 3 - 0` with RoCE left on everywhere, so both functions of each
port stay lanes. It suits a ring that already carries another engine's
two-lane traffic, with a subnet per cable and lane: no address changes and no
driver reload. The sending card marks frames for the opposite node with
another EtherType, so the card in between does not take them as its own. A
`tc` rule there, run by the card, restores the EtherType and sends the frame
out of the other port. The first lane of an opposite pair goes through one
neighbour and the second lane through the other.

The card forwards credits and decode collectives that put less than 40 KiB on
a lane. The host between opposite nodes relays prefill stripes and longer
decode rows. A thread receives each piece and sends it on
(`src/net/bulk_relay.hpp`). If the bulk slots are too small for the queue
to hold the outstanding pieces, the card forwards those rows directly.
Both lanes must identify the same two opposite pairs before the bus enables
the relay. Ordinary switched deployments keep their direct queue pairs.
Each node logs which ranks it passes on at startup, and how much it
passed on when it stops. The thread polls a core of its own while traffic flows
and sleeps after 100 ms without any. Either way every cable carries four bulk
streams in each direction.

Describe the ring in a node map (`sparknet topology example tp4-ring` from
[dgx-spark-networking](https://github.com/christopherowen/dgx-spark-networking)
prints one to edit). With no RDMA work running, on rank 0:

```sh
python3 scripts/ring4_fabric.py plan --map ring.json      # changes nothing
python3 scripts/ring4_fabric.py up --map ring.json
python3 scripts/ring4_fabric.py verify --map ring.json    # an RDMA ping on each forwarded route
python3 scripts/ring4_fabric.py settings --map ring.json  # DGPP_NODES and DGPP_NODE_OVERRIDES for .env
```

Every node needs passwordless `sudo`, a C compiler and the rdma-core
development headers. The systemd unit `dgpp-ring4` holds the setup on each
node. If its marker process dies, the unit takes the routes and rules down,
and queue pairs to the opposite node fail instead of losing frames quietly.
The setup does not survive a reboot. Stop DGPP before
`scripts/ring4_fabric.py down --map ring.json`. The unit records its additions
in `/run/dgpp-ring4-owned.json`. Cleanup checks the filter handles and route
metrics so a failed start leaves existing rules and routes alone. If a removal
fails, run `down` again after correcting the reported error.

The derived bulk pace is 28.3 Gb/s per queue pair, as on one lane. It allows
for both lanes of a pair taking the same way round. `status` shows the frames
each card forwarded.

The relay is there because the card's forwarding queues are short. At the
driver's default depth (`hairpin_queue_size` 1024) one holds 64 KiB. A bulk
stripe is 256 KiB and leaves its sender at line rate, and the folds of a decode
batch with several requests are about as long. When two of them meet at a port,
the queue overflows and RDMA has to send the lost frames again. A lower
`engine.bulk_pace_gbps` spaces the stripes out but does not shorten them, so it
does not help. `packet_seq_err` and `roce_adp_retrans` in
`/sys/class/infiniband/*/ports/1/hw_counters` count the resends. They should
stay still under load.

## Per-node differences

Shared defaults and overrides live in `.env`, not each deployment JSON:

```dotenv
DGPP_ROCE_DEVICES="rocep1s0f0 roceP2p1s0f0"
HF_HUB_CACHE="~/models/hub"
DGPP_RESIDENT_CACHE_DIR="~/dgpp/resident-cache"
DGPP_NGRAM_CACHE_DIR="~/.cache/dgpp/ngram"
DGPP_NODE_OVERRIDES='{"192.0.2.12":{"DGPP_ROCE_DEVICES":"rocep1s0f0 roceP2p1s0f0","HF_HUB_CACHE":"/srv/models/hub","DGPP_NGRAM_CACHE_DIR":"/mnt/nvme/ngram"}}'
```

Override keys must match a host in `DGPP_NODES` exactly. Accepted settings
include RoCE devices, GID indices, peer devices, HF hub cache, resident cache
directory, [local n-gram cache](configuration.md#local-n-gram-tables),
`DGPP_LOG_LEVEL` and `DGPP_MLOCK` (the L2 weight prefetcher's knobs are the
engine's `l2_prefetch*` keys since 2026-10-05, not node settings). `~/`
expands on the destination host; `$VARIABLE` substitution
and shell commands are not supported. `HF_HUB_CACHE` takes precedence over
`HF_HOME/hub`. The launcher forwards only these allowlisted site values, not
`.env` or its credentials. Direct native programs do not parse `.env`; use
the wrappers, a resolved config, or explicitly export their settings.

## Memory registration failures

`dgpp-serve` raises its soft `RLIMIT_MEMLOCK` to the existing hard limit before
CUDA/RDMA setup. It does this even with `DGPP_MLOCK=off`, which only disables
the later optional `mlockall` call. The bus starts before resident
model construction and before that optional pin.

Set `DGPP_LOG_LEVEL=debug` in `.env` or export it before launching to log the
limits before and after preparation, staging geometry, and each registration.
Both staging-block and bus-slab registration errors include the device, byte
count, access flags, CUDA pointer type/device, and the soft/hard limits and
`VmPin` captured immediately before the failed attempt, even at INFO level.

An `ENOMEM` registration failure can reflect a cumulative process memlock
limit. Registering one shared buffer on two devices charges its pages twice.
Compare the failing rank's logged limits with the successful rank and with any
standalone probe; rank 0 inherits the launcher's limits while peers inherit
their SSH session's limits. A 5 MiB allocation succeeding once does not prove
that a second registration fits. If the hard limit is insufficient, adjust the
launching session/service's memlock limit and verify the next startup log.
If the limits already permit the registrations, retain these diagnostics and
collect the kernel log for the same attempt to investigate pinning, DMA mapping
or driver resource failures.

### systemd launchers

A systemd unit's single-value `LimitMEMLOCK=` sets both the soft and hard
limits. With `LimitMEMLOCK=8M`, the server's soft-limit preparation leaves
both at 8 MiB; it cannot raise the hard limit. For a launcher running as a
system service, add this drop-in (replace `dgpp-launcher.service` with the
unit that starts your launcher or server):

```sh
sudo systemctl edit dgpp-launcher.service
```

```ini
[Service]
LimitMEMLOCK=infinity
```

Stop the existing DGPP deployment, then reload systemd and restart the
launcher service so newly started ranks inherit the new limit:

```sh
sudo systemctl daemon-reload
sudo systemctl restart dgpp-launcher.service
systemctl show dgpp-launcher.service -p LimitMEMLOCK -p LimitMEMLOCKSoft
```

The unit should report `infinity` for both limits. With
`DGPP_LOG_LEVEL=debug`, verify that each rank's startup log reports
`RLIMIT_MEMLOCK soft unlimited, hard unlimited`. Peer ranks inherit their
SSH session's limits, so check those separately if a peer still reports a
finite hard limit. Changing the unit does not update an already-running
rank's limits.

For a user service (`systemctl --user`), `LimitMEMLOCK=infinity` cannot
exceed the user manager's inherited hard limit. An administrator must first
raise that limit (for example, on the user's `user@.service` instance), and
the user manager must be restarted before relaunching the deployment. See
the resource-limit settings in
[systemd.exec](https://www.freedesktop.org/software/systemd/man/latest/systemd.exec.html).

## HTTP exposure

HTTP defaults to `0.0.0.0:18080`, accepting traffic on every IPv4 interface.
Setup prompts for the bind address; `scripts/setup.sh --http-bind ADDRESS`
sets it unattended. Choose `127.0.0.1` for local-only access or a specific
local LAN IPv4 address for one interface. Set `http.bind_host` and `http.port`
in the deployment JSON to override site defaults. The server does not enforce
API keys and does not implement TLS.

For individual remote access, use an SSH tunnel. For shared access, keep
DGPP on localhost behind an authenticated TLS reverse proxy. A starting
configuration is [deploy/nginx.example.conf](../deploy/nginx.example.conf).
Replace its hostname, certificate paths and password file before installation;
it is not installed or enabled automatically. Disable proxy response buffering
so SSE tokens arrive as produced, and set timeouts for long prefill requests.
See the NGINX documentation for [proxy buffering](https://nginx.org/en/docs/http/ngx_http_proxy_module.html#proxy_buffering)
and [basic authentication](https://nginx.org/en/docs/http/ngx_http_auth_basic_module.html).

The bundled diagnostic clients use plain HTTP to a host/port. Run them on
rank 0 or through a tunnel; they do not implement proxy authentication or TLS.
