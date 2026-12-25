"""List RoCE devices, Linux interfaces, IPs, MTUs and GID indices.

Run without arguments for this host, or with --config FILE to inspect every
node in a deployment over SSH. This is read-only: it does not change .env,
configure networking, open RDMA connections or require downloaded weights.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import cluster_doctor
from site_env import config_argument, resolve_config


def peer_devices(inventories, nodes):
    """Find the devices of nodes cabled to each other without a switch.

    Such a node has a different neighbour on each port, and its host routes
    say which port leads to which peer. For every node whose routes use more
    than one device this returns the lane device (the one most peers sit
    behind), its GID index and the device for each remaining peer:
    {node: {"device": name, "gid": index, "peers": {node: (name, index)}}}.
    Once one node shows the layout, a node whose routes all use one device
    belongs to it too, with no peers of its own: the end of a chain. Its
    routes still say which device and which GID. Nodes behind a switch have
    no such routes and are left out.
    """
    if len(nodes) < 3:
        return {}
    owner = {}
    for host in nodes:
        for row in inventories.get(host, []):
            for gid in row["gids"]:
                for address in [gid.get("address"), *(ip.split("/")[0] for ip in gid.get("ips", []))]:
                    if address:
                        owner.setdefault(address, host)
    result, one_device = {}, set()
    for host in nodes:
        leads = {}
        for row in inventories.get(host, []):
            for gid in row["gids"] if row["usable"] else []:
                for address in gid.get("host_routes", []):
                    if owner.get(address, host) != host:
                        leads.setdefault(owner[address], set()).add((row["device"], gid["index"]))
        # Two ports that both claim a peer are left to the operator.
        if not leads or any(len(ways) > 1 for ways in leads.values()):
            continue
        leads = {peer: next(iter(ways)) for peer, ways in leads.items()}
        counts = {}
        for device, _ in leads.values():
            counts[device] = counts.get(device, 0) + 1
        if len(counts) < 2:
            one_device.add(host)
        lane = min(counts, key=lambda device: (-counts[device], device))
        result[host] = {"device": lane,
                        "gid": next(index for device, index in leads.values() if device == lane),
                        "peers": {peer: leads[peer] for peer in nodes if peer in leads and leads[peer][0] != lane}}
    if len(result) == len(one_device):  # no node reaches its peers through two devices
        return {}
    return result


def peer_device_setting(found):
    """A node's DGPP_ROCE_PEER_DEVICES value, as .env takes it (node names)."""
    return " ".join(f"{peer}={device}@{index}" for peer, (device, index) in found["peers"].items())


def suggestions(inventory, found=None):
    if found:
        setting = {"DGPP_ROCE_DEVICES": found["device"], "DGPP_ROCE_GID_INDICES": str(found["gid"])}
        if found["peers"]:
            setting["DGPP_ROCE_PEER_DEVICES"] = peer_device_setting(found)
        return setting
    devices = [row for row in inventory if row["usable"]]
    if not 1 <= len(devices) <= 2:
        return None
    result = {"DGPP_ROCE_DEVICES": " ".join(row["device"] for row in devices)}
    if all(len(row["gids"]) == 1 for row in devices):
        result["DGPP_ROCE_GID_INDICES"] = " ".join(str(row["gids"][0]["index"]) for row in devices)
    return result


def selection(inventory, env):
    """Show the transport's device order, not a guess about cable connectivity."""
    explicit = env.get("DGPP_ROCE_DEVICES", "").split()
    devices = explicit or sorted(row["device"] for row in inventory
                                 if row["port"] == "1" and row["active"])
    indices = env.get("DGPP_ROCE_GID_INDICES", "").split()
    chosen = {"mode": "configured" if explicit else "automatic", "devices": devices,
              "gid_indices": indices or None}
    if env.get("DGPP_ROCE_PEER_DEVICES"):
        # The resolved form: RANK=DEVICE[@GID][,DEVICE[@GID]], one entry a peer.
        chosen["peer_devices"] = env["DGPP_ROCE_PEER_DEVICES"].split()
    return chosen


def inspect_cluster(cfg=None):
    """Collect inventories independently of CLI formatting or config writes."""
    if cfg:
        cluster_doctor.require_head(cfg["nodes"][0])
    nodes = cfg["nodes"] if cfg else ["localhost"]
    inventories = {}
    errors = {}
    selections = {}
    for rank, host in enumerate(nodes):
        try:
            if rank == 0:
                inventories[host] = cluster_doctor.roce_inventory()
            else:
                target = f"{cfg['ssh_user']}@{host}" if cfg["ssh_user"] else host
                result = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                                         target, "python3 - roce --spec '{}'"],
                                        input=Path(cluster_doctor.__file__).read_text(), text=True,
                                        capture_output=True, timeout=30)
                if result.returncode:
                    raise RuntimeError(result.stderr.strip() or "SSH discovery failed")
                inventories[host] = json.loads(result.stdout)
            selections[host] = selection(inventories[host], cfg["node_env"][rank] if cfg else {})
            if cfg and len(cfg["nodes"]) == 1:
                selections[host] = {"mode": "not needed (single node)", "devices": [], "gid_indices": None}
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            errors[host] = str(error)
    return {"inventories": inventories, "selections": selections, "errors": errors}


def print_report(report, nodes):
    inventories, selections, errors = (report[key] for key in ("inventories", "selections", "errors"))
    overrides = {}
    split = peer_devices(inventories, nodes)
    for rank, host in enumerate(nodes):
        if host in errors:
            print(f"\nFAIL {host}: inventory unknown: {errors[host]}")
            continue
        rows = inventories[host]
        print(f"\n{host}: verbs device / port -> Linux interface, IPs, MTU, RoCE-v2 GID")
        chosen = selections[host]
        print(f"  Deployment lane order ({chosen['mode']}): " + (" -> ".join(chosen["devices"]) or "none"))
        if chosen["devices"]:
            print("  GID indices: " + (" ".join(chosen["gid_indices"]) if chosen["gid_indices"] else "automatic; candidates below"))
        for entry in chosen.get("peer_devices", []):
            peer, _, ways = entry.partition("=")
            print(f"  Peer {nodes[int(peer)]}: through " + " and ".join(
                way.replace("@", ", GID index ") for way in ways.split(",")))
        if not rows:
            print("  No RDMA devices found. Check the driver and network setup.")
        for row in rows:
            status = "locally eligible" if row["usable"] else "not locally eligible"
            print(f"  {row['device']} / {row['port']}: {status}")
            for gid in row["gids"]:
                print(f"    {gid['interface'] or '?'}  {', '.join(gid['ips']) or gid['address']}  MTU {gid['mtu'] or '?'}  GID index {gid['index']} ({gid['address']})")
        setting = suggestions(rows, split.get(host))
        if host in split and split[host]["peers"]:
            print("  Host routes lead to peers through more than one device: one lane, and a device for the other peers.")
        elif host in split:
            print("  Host routes lead to every peer through one device: that device is the lane.")
        if setting is None:
            print("  Select one or two active port-1 devices with routable RoCE-v2 GIDs; no settings suggested.")
        elif rank == 0 and not split:
            print("  Candidate settings (not a connectivity recommendation):")
            for key, value in setting.items():
                print(f'  {key}="{value}"')
        else:
            overrides[host] = setting
    if overrides:
        print("\nPer-node candidate settings (merge with existing overrides):")
        print("DGPP_NODE_OVERRIDES='" + json.dumps(overrides, separators=(",", ":")) + "'")
    counts = {sum(row["usable"] for row in inventories[host]) for host in nodes if host not in errors}
    if split:
        print("\nThese nodes look cabled to each other without a switch. Every node takes one lane, and the forwarding "
              "between a node's two ports is network setup of its own: docs/networking.md#without-a-switch.")
    elif len(nodes) > 2 and len(counts) > 1:
        print("\nThe nodes have different numbers of eligible devices, and every node needs the same lane count. "
              "Nodes cabled to each other without a switch take one lane and DGPP_ROCE_PEER_DEVICES: "
              "docs/networking.md#without-a-switch.")
    print("\nBefore copying settings: match lane order by subnet across nodes, not by device name.")
    print("Multiple GIDs require choosing the intended network. Discovery does not test RDMA connectivity.")
    if errors:
        print("Some nodes could not be inspected. Fix SSH access from rank 0; omit --config to inspect only this host.")
    return 1 if errors else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=config_argument, help="inspect the first world_size nodes; run on rank 0")
    parser.add_argument("--json", action="store_true", help="print inventories, selections and per-node errors as JSON")
    args = parser.parse_args(argv)
    cfg = resolve_config(args.config) if args.config else None
    report = inspect_cluster(cfg)
    if args.json:
        print(json.dumps(report, indent=2))
        return 1 if report["errors"] else 0
    return print_report(report, cfg["nodes"] if cfg else ["localhost"])


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"RoCE discovery: {error}", file=sys.stderr)
        raise SystemExit(2)
