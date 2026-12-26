"""Run four Sparks cabled in a ring without giving up a lane.

Four nodes cabled 0 - 1 - 2 - 3 - 0 have no cable between opposite nodes. The
cards in between can forward that traffic in hardware. This tool sets that up
with RoCE left on everywhere, so both PCIe functions of each port stay lanes,
and prints the matching dgpp settings. The first lane of an opposite pair goes
through one neighbour and the second lane through the other, which puts the
same load on every cable.

  settings  print DGPP_NODES and DGPP_NODE_OVERRIDES for .env
  plan      print what `up` would do on each node
  up        start the forwarding on all four nodes
  verify    send RDMA traffic between opposite nodes on both lanes
  status    show each node's service and forwarded packet counts
  down      stop the forwarding and remove everything `up` added

settings, plan and status change nothing. up needs passwordless sudo, a C
compiler and the rdma-core development headers on every node. It adds host
routes, tc rules and one process for each marked route, and it neither reloads
a driver nor changes an address. Everything is held by the systemd unit
dgpp-ring4 and goes away with it, or with a reboot. Stop dgpp before `down`.

--map names the ring, in the node map format of dgx-spark-networking
(`sparknet topology example tp4-ring`): each node's rank in cable order,
management_ip, roce_peer_hcas (the devices to each neighbour, in lane order)
and roce_subnets.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import ipaddress
import json
import os
from pathlib import Path
import re
import secrets
import select
import shlex
import signal
import socket
import subprocess
import sys
import time

UNIT = "dgpp-ring4"
HOME = Path("/var/lib/dgpp-ring4")  # /run is mounted noexec on some systems
# A plan survives reboot, ownership of live network objects does not.
OWNED = Path("/run/dgpp-ring4-owned.json")
LOCK = Path("/run/lock/dgpp-ring4.lock")
MARKED = "0x88b5"  # the EtherType tools/ring4/roce_marker.c sets
PREFERENCE = 48100  # tc rule preferences of this tool: 48100 to 48107
RANKS = range(4)
LANES = range(2)


def run(command, **options):
    result = subprocess.run(command, text=True, capture_output=True, timeout=30, **options)
    if result.returncode:
        raise ValueError(f"{shlex.join(command)}: {result.stderr.strip() or f'exit {result.returncode}'}")
    return result.stdout


# ---- the plan: pure functions of the map and the nodes' inventories ----------


def middle(rank, lane):
    """The node between `rank` and its opposite on `lane`. Both ends agree."""
    low = min(rank, (rank + 2) % 4)
    return (low + 1) % 4 if lane == 0 else (low + 3) % 4


def ring_nodes(ring):
    """The map's nodes in rank order, checked for everything the plan relies on."""
    nodes = sorted(ring.get("nodes", []), key=lambda node: node.get("rank", -1))
    if [node.get("rank") for node in nodes] != list(RANKS):
        raise ValueError("the map must have ranks 0 to 3, in cable order")
    for node in nodes:
        rank, peers = node["rank"], node.get("roce_peer_hcas", {})
        if set(peers) != {str((rank + 1) % 4), str((rank + 3) % 4)}:
            raise ValueError(f"{node['name']}: roce_peer_hcas must name its two neighbours, {(rank + 3) % 4} and {(rank + 1) % 4}")
        devices = [device for lanes in peers.values() for device in lanes]
        if any(len(lanes) != len(LANES) for lanes in peers.values()) or len(set(devices)) != 4:
            raise ValueError(f"{node['name']}: roce_peer_hcas needs two different devices for each neighbour")
        if any(not re.fullmatch(r"[A-Za-z0-9_.:-]+", device) for device in devices):
            raise ValueError(f"{node['name']}: invalid device name")
        ipaddress.IPv4Address(node["management_ip"])
    for node in nodes:
        for lane in LANES:
            peer = nodes[(node["rank"] + 1) % 4]
            ours, theirs = (ipaddress.IPv4Network(a["roce_subnets"][a["roce_peer_hcas"][str(b["rank"])][lane]])
                            for a, b in ((node, peer), (peer, node)))
            if ours != theirs:
                raise ValueError(f"lane {lane} between {node['name']} and {peer['name']} has two subnets, {ours} and {theirs}")
    return nodes


def problems(node, ports):
    """Why this node's ports cannot carry the ring, one line each."""
    found = []
    for device, port in ports.items():
        def need(ok, text):
            if not ok:
                found.append(f"{node['name']} {device}: {text}")
        if "error" in port:
            need(False, port["error"])
            continue
        need(port["up"] and port["mtu"] >= 4200, "the link must be up with an MTU of 4200 or more")
        need(port["address"] is not None, f"needs exactly one IPv4 address in {node['roce_subnets'][device]}")
        need(port["gid"] is not None, "needs one RoCE v2 GID for that address")
        need(port["hw_tc"], f"turn on hardware TC offload: sudo ethtool -K {port['netdev']} hw-tc-offload on")
        need(port["mode"] == "legacy", f"the eswitch must be in legacy mode, not {port['mode']}")
    if not found:
        for lane in LANES:
            pair = [ports[lanes[lane]]["pci"].rpartition(".")[0] for lanes in node["roce_peer_hcas"].values()]
            if pair[0] != pair[1]:
                found.append(f"{node['name']}: lane {lane} uses functions of two PCI devices, which cannot forward to each other")
    return found


def build_plan(nodes, inventories):
    """What each rank adds: routes and marks for its own frames, rules for the frames it forwards."""
    plan = {rank: {"routes": [], "rules": [], "marks": []} for rank in RANKS}

    def port(rank, neighbour, lane):
        device = nodes[rank]["roce_peer_hcas"][str(neighbour)][lane]
        return device, inventories[rank][device]

    for rank in RANKS:
        far = (rank + 2) % 4
        for lane in LANES:
            between = middle(rank, lane)
            device, source = port(rank, between, lane)
            _, entry = port(between, rank, lane)
            _, leave = port(between, far, lane)
            _, target = port(far, between, lane)
            plan[rank]["routes"].append([f"{target['address']}/32", "via", entry["address"], "dev", source["netdev"],
                                         "src", source["address"]])
            plan[rank]["marks"].append([device, source["address"], target["address"]])
            plan[between]["rules"].append({
                "dev": entry["netdev"], "pref": PREFERENCE + 2 * rank + lane, "from": rank, "to": far, "lane": lane,
                "match": ["src_mac", source["mac"], "dst_mac", entry["mac"]],
                "action": ["action", "pedit", "ex", "munge", "eth", "type", "set", "0x0800", "pipe",
                           "action", "pedit", "ex", "munge", "eth", "dst", "set", target["mac"], "pipe",
                           "action", "mirred", "egress", "redirect", "dev", leave["netdev"]]})
    return plan


def settings(nodes, inventories):
    """The .env values. The lane devices lead to the next node; the other two peers are listed."""
    names = [node["management_ip"] for node in nodes]
    overrides = {}
    for rank in RANKS:
        ways = nodes[rank]["roce_peer_hcas"]
        after, before, far = (rank + 1) % 4, (rank + 3) % 4, (rank + 2) % 4

        def entry(peer, devices):
            return f"{names[peer]}=" + ",".join(f"{d}@{inventories[rank][d]['gid']}" for d in devices)

        overrides[names[rank]] = {
            "DGPP_ROCE_DEVICES": " ".join(ways[str(after)]),
            "DGPP_ROCE_GID_INDICES": " ".join(str(inventories[rank][d]["gid"]) for d in ways[str(after)]),
            "DGPP_ROCE_PEER_DEVICES": " ".join((
                entry(far, [ways[str(middle(rank, lane))][lane] for lane in LANES]), entry(before, ways[str(before)])))}
    return {"DGPP_NODES": " ".join(names), "DGPP_NODE_OVERRIDES": json.dumps(overrides, separators=(",", ":"))}


# ---- on a node ----------------------------------------------------------------


def devlink(*command):
    return json.loads(run(["devlink", "-j", "dev", *command]))


def inspect_port(device, subnet, root=Path("/sys/class/infiniband")):
    """One RDMA device's state. Reads only."""
    base = root / device
    if not base.is_dir():
        return {"error": "no such RDMA device"}
    netdevs = sorted(path.name for path in (base / "device/net").iterdir())
    if len(netdevs) != 1:
        return {"error": f"expected one network interface, found {netdevs}"}
    netdev, pci = netdevs[0], (base / "device").resolve().name
    link = json.loads(run(["ip", "-j", "address", "show", "dev", netdev]))[0]
    addresses = [a["local"] for a in link["addr_info"]
                 if a["family"] == "inet" and ipaddress.IPv4Address(a["local"]) in ipaddress.IPv4Network(subnet)]
    address = addresses[0] if len(addresses) == 1 else None
    gids = []
    for path in (base / "ports/1/gids").iterdir() if address else ():
        try:
            kind = (base / "ports/1/gid_attrs/types" / path.name).read_text().strip()
            mapped = ipaddress.IPv6Address(path.read_text().strip()).ipv4_mapped
        except OSError:  # an empty slot has no type
            continue
        if kind == "RoCE v2" and str(mapped) == address:
            gids.append(int(path.name))
    queues = {}
    for name in ("hairpin_num_queues", "hairpin_queue_size"):
        try:
            queues[name] = devlink("param", "show", f"pci/{pci}", "name", name)["param"][f"pci/{pci}"][0]["values"][0]["value"]
        except (ValueError, KeyError, IndexError):
            queues[name] = None
    return {"netdev": netdev, "pci": pci, "mac": link["address"], "mtu": link["mtu"],
            "up": link.get("operstate") == "UP", "address": address, "gid": gids[0] if len(gids) == 1 else None,
            "hw_tc": "hw-tc-offload: on" in run(["ethtool", "-k", netdev]),
            "mode": devlink("eswitch", "show", f"pci/{pci}")["dev"][f"pci/{pci}"]["mode"], **queues}


def inspect(subnets):
    result = {}
    for device, subnet in subnets.items():
        try:
            result[device] = inspect_port(device, subnet)
        except (OSError, ValueError, KeyError, IndexError, subprocess.SubprocessError) as error:
            result[device] = {"error": str(error)}
    return result


def ingress(dev, *options):
    return json.loads(run(["tc", *options, "-j", "filter", "show", "dev", dev, "ingress"]) or "[]")


def rule_command(verb, rule):
    return ["tc", "filter", verb, "dev", rule["dev"], "ingress", "protocol", MARKED,
            "pref", str(rule["pref"]), "handle", str(rule["handle"]), "flower"]


def save_owned(owned):
    """Publish only successful additions to ExecStopPost and down."""
    if any(owned.values()):
        temp = OWNED.with_suffix(".tmp")
        temp.write_text(json.dumps(owned))
        temp.replace(OWNED)
    else:
        OWNED.unlink(missing_ok=True)


def remove_route(route):
    dest, _, gateway, _, dev, _, source, _, metric = route
    routes = json.loads(run(["ip", "-j", "route", "show", "exact", dest]))
    if any(r.get("metric") == int(metric) and r.get("dev") == dev and
           r.get("gateway") == gateway and r.get("prefsrc") == source for r in routes):
        run(["ip", "route", "del", *route])


def remove_rule(rule):
    if any(matches(rule, r) for r in ingress(rule["dev"])):
        run(rule_command("del", rule))


def remove_clsact(dev):
    if (any(q.get("kind") == "clsact" for q in qdiscs(dev)) and not ingress(dev)
            and not json.loads(run(["tc", "-j", "filter", "show", "dev", dev, "egress"]) or "[]")):
        run(["tc", "qdisc", "del", "dev", dev, "clsact"])


def clean(owned):
    """Undo this run's additions. Keep failed removals for the next cleanup."""
    errors = []
    for kind, remove in (("routes", remove_route), ("rules", remove_rule), ("clsact", remove_clsact)):
        for item in owned[kind][:]:
            if kind == "clsact" and any(rule["dev"] == item for rule in owned["rules"]):
                continue  # retry after the failed filter removal
            try:
                remove(item)
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                errors.append(str(error))
                continue
            owned[kind].remove(item)
            save_owned(owned)
    if errors:
        raise ValueError("\n".join(errors))


def matches(rule, entry):
    return (entry.get("pref") == rule["pref"] and entry.get("kind") == "flower"
            and entry.get("options", {}).get("handle") == rule["handle"])


def qdiscs(dev):
    return json.loads(run(["tc", "-j", "qdisc", "show", "dev", dev]))


def install(plan, owned):
    for route in plan["routes"]:
        if run(["ip", "route", "show", "exact", route[0]]).strip():
            raise ValueError(f"a route to {route[0]} already exists; it is not this tool's to replace")
    for rule in plan["rules"]:
        if any(r.get("pref") == rule["pref"] for r in ingress(rule["dev"])):
            raise ValueError(f"{rule['dev']}: tc preference {rule['pref']} is already in use")

    # A fresh handle and route metric distinguish our entries from replacements
    # installed at the same preference or destination during the unit's lifetime.
    for entry in plan["rules"]:
        dev = entry["dev"]
        if not any(q.get("kind") in ("clsact", "ingress") for q in qdiscs(dev)):
            run(["tc", "qdisc", "add", "dev", dev, "clsact"])
            owned["clsact"].append(dev)
            save_owned(owned)
        rule = dict(entry, handle=secrets.randbelow(2**31 - 1) + 1)
        run([*rule_command("add", rule), "skip_sw", *rule["match"], *rule["action"]])
        owned["rules"].append(rule)
        save_owned(owned)
        if not any(matches(rule, r) and r["options"].get("in_hw") for r in ingress(dev)):
            raise ValueError(f"{dev}: the card did not take forwarding rule {rule['pref']}")
    for entry in plan["routes"]:
        route = [*entry, "metric", str(secrets.randbelow(2**31 - 1) + 1)]
        run(["ip", "route", "add", *route])
        owned["routes"].append(route)
        save_owned(owned)


def notify(state):
    address = os.environ.get("NOTIFY_SOCKET")
    if address:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as out:
            out.connect("\0" + address[1:] if address.startswith("@") else address)
            out.send(state.encode())


def hold(plan):
    """Set the node up, keep the marks alive, and undo everything on the way out."""
    if OWNED.exists():
        raise ValueError("unfinished forwarding cleanup; run down first")
    stopped = None

    # Finish recording any in-progress addition before unwinding on SIGTERM.
    def stop(number, _frame):
        nonlocal stopped
        stopped = number

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    owned = {"routes": [], "rules": [], "clsact": []}
    marks = []
    try:
        install(plan, owned)
        for mark in plan["marks"]:
            if stopped:
                break
            process = subprocess.Popen([str(HOME / "roce_marker"), *mark], stdout=subprocess.PIPE, text=True)
            marks.append(process)
            ready = select.select([process.stdout], [], [], 10)[0] and process.stdout.readline().strip()
            if ready != f"READY {mark[0]}":
                raise ValueError(f"{mark[0]}: could not mark frames for {mark[2]}")
        if not stopped:
            notify("READY=1")
            print("forwarding is up", flush=True)
        while not stopped:
            if any(process.poll() is not None for process in marks):
                raise ValueError("a marker process died; taking the forwarding down")
            time.sleep(0.5)
        if stopped != signal.SIGTERM:
            raise SystemExit(1)
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        for process in marks:
            process.terminate()
        for process in marks:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
        clean(owned)


# ---- from rank 0, over SSH ------------------------------------------------------


class Ring:
    def __init__(self, path):
        self.map = json.loads(Path(path).read_text())
        self.nodes = ring_nodes(self.map)

    def ssh(self, rank, command, stdin=None, timeout=60):
        node, user = self.nodes[rank], self.map.get("ssh_user")
        target = f"{user}@{node['management_ip']}" if user else node["management_ip"]
        result = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", target, command],
                                input=stdin, text=True, capture_output=True, timeout=timeout)
        if result.returncode:
            raise ValueError(f"{node['name']}: {(result.stderr or result.stdout).strip() or f'exit {result.returncode}'}")
        return result.stdout

    def everywhere(self, work):
        """Run work(rank) on all nodes at once. Finish them all before reporting a failure."""
        with ThreadPoolExecutor(len(RANKS)) as pool:
            jobs = [pool.submit(work, rank) for rank in RANKS]
        failures = [str(job.exception()) for job in jobs if job.exception()]
        if failures:
            raise ValueError("\n".join(failures))
        return [job.result() for job in jobs]

    def inventories(self):
        source = Path(__file__).read_text()
        found = self.everywhere(lambda rank: json.loads(self.ssh(
            rank, "sudo -n python3 - inspect " + shlex.quote(json.dumps(self.nodes[rank]["roce_subnets"])), source)))
        errors = [line for node, ports in zip(self.nodes, found) for line in problems(node, ports)]
        if errors:
            raise ValueError("\n".join(errors))
        return found

    def up(self):
        inventories = self.inventories()
        plan = build_plan(self.nodes, inventories)
        shallow = sorted({node["name"] for node, ports in zip(self.nodes, inventories)
                          for port in ports.values() if (port["hairpin_queue_size"] or 0) < 8192})
        source = Path(__file__).read_text()
        marker = (Path(__file__).resolve().parents[1] / "tools/ring4/roce_marker.c").read_text()

        def install(rank):
            state = self.ssh(rank, f"systemctl is-active {UNIT} || true").strip()
            if state not in ("inactive", "failed", "unknown"):
                raise ValueError(f"{self.nodes[rank]['name']}: {UNIT} is {state}; run down first")
            self.ssh(rank, f"sudo -n mkdir -p -m 0755 {HOME}")
            for name, text in (("ring4_fabric.py", source), ("roce_marker.c", marker), ("plan.json", json.dumps(plan[rank]))):
                self.ssh(rank, f"sudo -n tee {HOME / name} > /dev/null", text)
            self.ssh(rank, f"cd {HOME} && sudo -n cc -std=c11 -O2 -Wall -Wextra -Werror roce_marker.c -o roce_marker -libverbs -lmlx5")

        def start(rank):
            script = f"/usr/bin/python3 {HOME / 'ring4_fabric.py'}"
            self.ssh(rank, f"sudo -n systemctl reset-failed {UNIT} 2>/dev/null; sudo -n systemd-run --quiet --collect --unit={UNIT} "
                     "--service-type=notify --property=TimeoutStartSec=60 --property=KillMode=mixed "
                     f"--property='ExecStopPost={script} clean' {script} hold")

        self.everywhere(install)
        try:
            self.everywhere(start)
        except ValueError as error:
            try:
                self.down()
            except ValueError as undo:
                error = f"{error}\nand cleaning up failed: {undo}"
            raise ValueError(f"{error}\nthe forwarding is down again; see journalctl -u {UNIT}") from None
        if shallow:
            print(f"note: hairpin queues are below 8192 entries on {', '.join(shallow)}. Bursts can overflow them, "
                  "which RDMA repairs by sending again; watch the retransmission counters under load.")

    def down(self):
        def stop(rank):
            self.ssh(rank, f"set -e; if systemctl is-active --quiet {UNIT}; then sudo -n systemctl stop {UNIT}; fi; "
                     f"if test -e {OWNED}; then sudo -n python3 {HOME}/ring4_fabric.py clean; fi; sudo -n rm -rf {HOME}")
        self.everywhere(stop)

    def status(self):
        def one(rank):
            state = self.ssh(rank, f"systemctl is-active {UNIT} || true").strip()
            if state != "active":
                return f"{self.nodes[rank]['name']}: {state}"
            lines = [f"{self.nodes[rank]['name']}: {state}"]
            for rule in json.loads(self.ssh(rank, f"sudo -n python3 {HOME}/ring4_fabric.py counters")):
                lines.append(f"  forwards {self.nodes[rule['from']]['name']} to {self.nodes[rule['to']]['name']} "
                             f"on lane {rule['lane']}: {rule['packets']} packets, {rule['drops']} drops")
            return "\n".join(lines)
        reports = self.everywhere(one)
        print("\n".join(reports))
        return all(": active" in report for report in reports)

    def verify(self):
        """An RDMA ping between opposite nodes, over each lane's route, one at a time."""
        inventories = self.inventories()
        for rank in (0, 1):
            for lane in LANES:
                far, between = rank + 2, middle(rank, lane)
                ends = [(end, self.nodes[end]["roce_peer_hcas"][str(between)][lane]) for end in (far, rank)]
                commands = [f"timeout 20 ibv_rc_pingpong -d {device} -g {inventories[end][device]['gid']} -m 4096 -s 4096 "
                            f"-n 20000 -p {18600 + 2 * rank + lane}" for end, device in ends]
                with ThreadPoolExecutor(1) as pool:
                    server = pool.submit(self.ssh, far, commands[0])
                    time.sleep(1)
                    try:
                        output = self.ssh(rank, f"{commands[1]} {self.nodes[far]['management_ip']}")
                    finally:
                        server.exception()
                    server.result()
                usec = re.search(r"= ([0-9.]+) usec/iter", output)
                print(f"{self.nodes[rank]['name']} to {self.nodes[far]['name']}, lane {lane} through "
                      f"{self.nodes[between]['name']}: {usec[1] if usec else '?'} us for 4 KiB there and back")


def counters(plan):
    result = []
    for rule in plan["rules"]:
        packets = drops = 0
        for row in ingress(rule["dev"], "-s"):
            if row.get("pref") == rule["pref"]:
                stats = [action.get("stats", {}) for action in row.get("options", {}).get("actions", [])]
                packets = max([packets, *(s.get("hw_packets", s.get("packets", 0)) for s in stats)])
                drops += sum(s.get("drops", 0) for s in stats)
        result.append({key: rule[key] for key in ("from", "to", "lane")} | {"packets": packets, "drops": drops})
    return result


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["inspect"]:  # the parts a node runs for rank 0
        print(json.dumps(inspect(json.loads(argv[1]))))
        return 0
    if argv == ["counters"]:
        print(json.dumps(counters(json.loads((HOME / "plan.json").read_text()))))
        return 0
    if argv in (["hold"], ["clean"]):
        with LOCK.open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if argv == ["hold"]:
                hold(json.loads((HOME / "plan.json").read_text()))
            elif OWNED.exists():
                clean(json.loads(OWNED.read_text()))
        return 0
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("settings", "plan", "up", "verify", "status", "down"))
    parser.add_argument("--map", required=True, help="the ring's node map (JSON)")
    args = parser.parse_args(argv)
    ring = Ring(args.map)
    if args.action == "settings":
        for key, value in settings(ring.nodes, ring.inventories()).items():
            print(f"{key}='{value}'" if key == "DGPP_NODE_OVERRIDES" else f'{key}="{value}"')
    elif args.action == "plan":
        print(json.dumps(build_plan(ring.nodes, ring.inventories()), indent=2))
    elif args.action == "status":
        return 0 if ring.status() else 1
    else:
        getattr(ring, args.action)()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        print(f"ring4: {error}", file=sys.stderr)
        raise SystemExit(2)
