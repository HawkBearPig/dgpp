"""Portable setup and process ownership checks; no GPU, SSH or model needed."""
import argparse
import contextlib
import io
import json
import os
import re
from pathlib import Path
import runpy
import signal
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import cluster_doctor
import cluster_process
import discover_roce
from humaneval_program import humaneval_program
import prepare_data
import site_env


def shipped_scripts():
    """Names of the files scripts/ ships. In a checkout that is what Git
    tracks, because a working tree may also hold local files. Elsewhere it is
    every file in the directory."""
    try:
        listed = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z", "--", "scripts"],
                                capture_output=True, text=True, timeout=30)
    except OSError:
        listed = None
    if listed is not None and listed.returncode == 0 and listed.stdout:
        names = (name.partition("/")[2] for name in listed.stdout.split("\0") if name)
        return sorted(name for name in names if "/" not in name)
    return sorted(path.name for path in (ROOT / "scripts").iterdir() if path.is_file())


class PortabilityTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = self.root / "cluster.json"
        self.config.write_text(json.dumps({"model": "org/model", "world_size": 1}))
        self.env_file = self.root / ".env"
        self.env_file.write_text('DGPP_NODES="127.0.0.1"\n')
        self.env = {"PATH": os.environ["PATH"], "DGPP_ENV_FILE": str(self.env_file),
                    "DGPP_CLUSTER_CONFIG": str(self.config)}
        self.values = site_env.settings(self.env)

    def test_default_binding_and_deployment_http_override(self):
        resolved = site_env.resolve_config(self.config, self.values)
        self.assertEqual(resolved["http"], {"bind_host": "0.0.0.0", "port": 18080})
        self.config.write_text(json.dumps({"model": "org/model", "world_size": 1,
                                         "http": {"bind_host": "127.0.0.1", "port": 8080}}))
        resolved = site_env.resolve_config(self.config, self.values)
        self.assertEqual(resolved["http"], {"bind_host": "127.0.0.1", "port": 8080})
        self.assertEqual(resolved["ports"]["http"], 8080)
        with patch.dict(os.environ, self.env, clear=True):
            self.assertEqual(site_env.default_host(), "127.0.0.1")
            self.assertEqual(site_env.http_port(), 8080)

    def test_nvme_cache_block_passes_through_and_is_checked(self):
        # The cold tier's top-level block (issue #26) rides the resolved config
        # as written; its keys and types are checked by name.
        self.config.write_text(json.dumps({"model": "org/model", "world_size": 1,
                                         "nvme_cache": {"enabled": True, "path": "/nvme/dgpp",
                                                        "capacity_gib": 64, "min_tokens": 2048,
                                                        "chunk_mib": 32, "max_ops": 2, "reserve_gib": 2.5,
                                                        "persist": False, "allow_buffered": True,
                                                        "op_timeout_s": 30}}))
        resolved = site_env.resolve_config(self.config, self.values)
        self.assertEqual(resolved["nvme_cache"], {"enabled": True, "path": "/nvme/dgpp",
                                                  "capacity_gib": 64, "min_tokens": 2048,
                                                  "chunk_mib": 32, "max_ops": 2, "reserve_gib": 2.5,
                                                  "persist": False, "allow_buffered": True,
                                                  "op_timeout_s": 30})
        self.config.write_text(json.dumps({"model": "org/model", "world_size": 1}))
        self.assertNotIn("nvme_cache", site_env.resolve_config(self.config, self.values))
        for nvme in ({"enabled": True}, {"enabled": 1}, {"capacity_gib": -1}, {"capacity_gib": True},
                     {"path": ""}, {"min_tokens": 1.5}, {"size": 3}, [], {"chunk_mib": 2}, {"chunk_mib": 8192},
                     {"chunk_mib": 1.5}, {"max_ops": 0}, {"max_ops": 257}, {"reserve_gib": -1},
                     {"reserve_gib": True}, {"persist": 1}, {"allow_buffered": 1}, {"op_timeout_s": -1},
                     {"op_timeout_s": 1.5}, {"op_timeout_s": 90000}):
            with self.subTest(nvme=nvme):
                self.config.write_text(json.dumps({"model": "org/model", "world_size": 1, "nvme_cache": nvme}))
                with self.assertRaises(ValueError):
                    site_env.resolve_config(self.config, self.values)

    def test_nvme_reuse_binding_survives_resolution(self):
        cache = {"enabled": True, "capacity_gib": 64, "reuse_binding": "0123456789abcdef"}
        self.config.write_text(json.dumps({"model": "org/model", "world_size": 1, "nvme_cache": cache}))
        resolved = site_env.server_config(site_env.resolve_config(self.config, self.values))
        self.assertEqual(resolved["nvme_cache"], cache)
        for changes in ({"reuse_binding": True}, {"reuse_binding": "../cache"},
                        {"reuse_binding": "0123456789abcdeF"}, {"reuse_binding": "0123"},
                        {"enabled": False}, {"persist": False}):
            with self.subTest(changes=changes):
                self.config.write_text(json.dumps({"model": "org/model", "world_size": 1,
                                                  "nvme_cache": {**cache, **changes}}))
                with self.assertRaisesRegex(ValueError, "nvme_cache.reuse_binding"):
                    site_env.resolve_config(self.config, self.values)

    def test_nvme_required_mount_survives_resolution(self):
        for mount in ("", "/", "/mnt/cache", "/mnt/space tab\tback\\line\n"):
            cache = {"enabled": True, "capacity_gib": 64, "required_mount": mount}
            self.config.write_text(json.dumps({"model": "org/model", "world_size": 1, "nvme_cache": cache}))
            resolved = site_env.server_config(site_env.resolve_config(self.config, self.values))
            self.assertEqual(resolved["nvme_cache"], cache)
        for mount in (True, None, 1, [], "relative", "~/cache", "/cache\0suffix"):
            with self.subTest(mount=mount):
                self.config.write_text(json.dumps({"model": "org/model", "world_size": 1,
                                                  "nvme_cache": {"required_mount": mount}}))
                with self.assertRaisesRegex(ValueError, "nvme_cache.required_mount"):
                    site_env.resolve_config(self.config, self.values)

    def test_http_types_and_ports_rejected(self):
        for http in ({"bind_host": 0}, {"bind_host": "localhost"}, {"port": True}, {"port": 0}, {"host": "a"}):
            with self.subTest(http=http):
                self.config.write_text(json.dumps({"model": "org/model", "world_size": 1, "http": http}))
                with self.assertRaises(ValueError):
                    site_env.resolve_config(self.config, self.values)

    def test_cache_and_lane_overrides(self):
        values = {**self.values, "DGPP_NODES": "head peer", "HF_HOME": "~/cache",
                  "DGPP_ROCE_DEVICES": "nic0 nic1", "DGPP_ROCE_GID_INDICES": "3 4",
                  "DGPP_NODE_OVERRIDES": json.dumps({"peer": {"HF_HUB_CACHE": "/cache/hub", "DGPP_ROCE_DEVICES": "nic2 nic3"}})}
        envs = site_env.node_environments(values)
        self.assertEqual(envs[0]["HF_HUB_CACHE"], "~/cache/hub")
        self.assertEqual(envs[1]["HF_HUB_CACHE"], "/cache/hub")
        self.assertEqual(envs[1]["DGPP_ROCE_DEVICES"], "nic2 nic3")
        self.assertIn('"$HOME"/', site_env.shell_prefix(envs[0]))
        for override in ({"outsider": {}}, {"head": {"HF_TOKEN": "secret"}}, {"head": {"DGPP_ROCE_GID_INDICES": "1"}}):
            with self.assertRaises(ValueError):
                site_env.node_environments({**values, "DGPP_NODE_OVERRIDES": json.dumps(override)})

    def test_peer_device_overrides(self):
        values = {**self.values, "DGPP_NODES": "head left right far",
                  "DGPP_ROCE_DEVICES": "nic1", "DGPP_ROCE_GID_INDICES": "5"}
        def environments(overrides, nodes=None, **site):
            return site_env.node_environments({**values, **site, "DGPP_NODE_OVERRIDES": json.dumps(overrides)}, nodes)
        overrides = {"head": {"DGPP_ROCE_PEER_DEVICES": "far=nic0@5"},
                     "left": {"DGPP_ROCE_PEER_DEVICES": "right=nic0 far=nic2@3"}}
        # Node names become ranks. A three-node deployment drops the entries for the fourth node.
        self.assertEqual([env.get("DGPP_ROCE_PEER_DEVICES") for env in environments(overrides)],
                         ["3=nic0@5", "2=nic0 3=nic2@3", None, None])
        self.assertEqual([env.get("DGPP_ROCE_PEER_DEVICES") for env in environments(overrides, ["head", "left", "right"])],
                         [None, "2=nic0", None])
        for peers in ("left=nic0", "outsider=nic0", "right", "right=", "right=nic0@", "right=nic0@256",
                      "right=nic0 right=nic2"):
            with self.subTest(peers=peers), self.assertRaisesRegex(ValueError, "DGPP_ROCE_PEER_DEVICES for left"):
                environments({"left": {"DGPP_ROCE_PEER_DEVICES": peers}})
        # A listed peer has a device for each lane, in lane order.
        both = {"DGPP_ROCE_DEVICES": "nic1 nic3", "DGPP_ROCE_GID_INDICES": "5 5"}
        self.assertEqual(environments({"left": {"DGPP_ROCE_PEER_DEVICES": "right=nic0@05,nic2 far=nic0,nic3@3"}},
                                      **both)[1]["DGPP_ROCE_PEER_DEVICES"], "2=nic0@5,nic2 3=nic0,nic3@3")
        for peers, site in ((overrides["head"], both), ({"DGPP_ROCE_PEER_DEVICES": "far=nic0,nic2"}, {})):
            with self.subTest(peers=peers), self.assertRaisesRegex(ValueError, "a device for each lane"):
                environments({"head": peers}, **site)
        for peers in ("right=nic0,", "right=,nic0", "right=nic0,nic0@3", "right=nic0,nic2@256"):
            with self.subTest(peers=peers), self.assertRaisesRegex(ValueError, "DGPP_ROCE_PEER_DEVICES for left"):
                environments({"left": {"DGPP_ROCE_PEER_DEVICES": peers}}, **both)
        # The binary reads at most three digits of an index, so the launcher writes one spelling.
        self.assertEqual(environments({"left": {"DGPP_ROCE_PEER_DEVICES": "right=nic0@0005"}})[1]["DGPP_ROCE_PEER_DEVICES"],
                         "2=nic0@5")

    @staticmethod
    def cable_port(device, address, routes):
        """A cabled port as a node's inventory reports it: one address, and the host routes through it."""
        return {"device": device, "port": "1", "active": True, "usable": True, "gids": [
            {"index": 3, "address": address, "interface": "eth_" + device, "mtu": 9000,
             "ips": [address + "/24"], "host_routes": routes}]}

    def chain_inventories(self):
        """Four nodes cabled a - b - c - d, as their own inventories report them:
        one subnet, and a host route through the port that leads to each peer."""
        row = self.cable_port
        a1, b0, b1, c0, c1, d0 = ("198.51.100." + last for last in ("11", "20", "21", "30", "31", "40"))
        return {"a": [row("nic1", a1, [b0, c0, d0])],
                "b": [row("nic0", b0, [a1]), row("nic1", b1, [c0, d0])],
                "c": [row("nic0", c0, [a1, b1]), row("nic1", c1, [d0])],
                "d": [row("nic0", d0, [a1, b1, c1])]}

    def ring_inventories(self):
        """The same four with a fourth cable from d back to a. Every node reaches its two
        neighbours directly, a and c reach each other through b, and b and d through c."""
        row = self.cable_port
        a0, a1, b0, b1, c0, c1, d0, d1 = ("198.51.100." + last
                                          for last in ("10", "11", "20", "21", "30", "31", "40", "41"))
        return {"a": [row("nic0", a0, [d1]), row("nic1", a1, [b0, c0])],
                "b": [row("nic0", b0, [a1]), row("nic1", b1, [c0, d0])],
                "c": [row("nic0", c0, [a1, b1]), row("nic1", c1, [d0])],
                "d": [row("nic0", d0, [b1, c1]), row("nic1", d1, [a0])]}

    def test_host_routes_show_which_device_leads_to_which_peer(self):
        nodes = ["a", "b", "c", "d"]
        inventories = self.chain_inventories()
        found = discover_roce.peer_devices(inventories, nodes)
        # The lane device is the one most peers sit behind. The end nodes have one port and name no peer.
        self.assertEqual(found, {"a": {"device": "nic1", "gid": 3, "peers": {}},
                                 "b": {"device": "nic1", "gid": 3, "peers": {"a": ("nic0", 3)}},
                                 "c": {"device": "nic0", "gid": 3, "peers": {"d": ("nic1", 3)}},
                                 "d": {"device": "nic0", "gid": 3, "peers": {}}})
        # The printed candidates are settings the launcher takes, and it turns the names into ranks.
        output = io.StringIO()
        selections = {host: discover_roce.selection(inventories[host], {}) for host in nodes}
        with contextlib.redirect_stdout(output):
            discover_roce.print_report({"inventories": inventories, "selections": selections, "errors": {}}, nodes)
        printed = re.search(r"^DGPP_NODE_OVERRIDES='(.*)'$", output.getvalue(), re.M)[1]
        self.assertEqual(json.loads(printed)["b"], {"DGPP_ROCE_DEVICES": "nic1", "DGPP_ROCE_GID_INDICES": "3",
                                                    "DGPP_ROCE_PEER_DEVICES": "a=nic0@3"})
        self.assertEqual(json.loads(printed)["d"], {"DGPP_ROCE_DEVICES": "nic0", "DGPP_ROCE_GID_INDICES": "3"})
        self.assertIn("docs/networking.md#without-a-switch", output.getvalue())
        environments = site_env.node_environments({**self.values, "DGPP_NODES": " ".join(nodes),
                                                   "DGPP_NODE_OVERRIDES": printed})
        self.assertEqual([env.get("DGPP_ROCE_PEER_DEVICES") for env in environments], [None, "0=nic0@3", "3=nic1@3", None])
        self.assertEqual([env["DGPP_ROCE_DEVICES"] for env in environments], ["nic1", "nic1", "nic0", "nic0"])
        # A configured node shows the device of each listed peer by name.
        selections["b"] = discover_roce.selection(inventories["b"], environments[1])
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            discover_roce.print_report({"inventories": inventories, "selections": selections, "errors": {}}, nodes)
        self.assertIn("Peer a: through nic0, GID index 3", output.getvalue())

    def test_a_ring_gives_every_node_a_device_for_one_peer(self):
        nodes = ["a", "b", "c", "d"]
        inventories = self.ring_inventories()
        # Two peers sit behind one port and the third behind the other, on every node.
        self.assertEqual(discover_roce.peer_devices(inventories, nodes),
                         {"a": {"device": "nic1", "gid": 3, "peers": {"d": ("nic0", 3)}},
                          "b": {"device": "nic1", "gid": 3, "peers": {"a": ("nic0", 3)}},
                          "c": {"device": "nic0", "gid": 3, "peers": {"d": ("nic1", 3)}},
                          "d": {"device": "nic0", "gid": 3, "peers": {"a": ("nic1", 3)}}})
        output = io.StringIO()
        selections = {host: discover_roce.selection(inventories[host], {}) for host in nodes}
        with contextlib.redirect_stdout(output):
            discover_roce.print_report({"inventories": inventories, "selections": selections, "errors": {}}, nodes)
        self.assertNotIn("every peer through one device", output.getvalue())
        printed = re.search(r"^DGPP_NODE_OVERRIDES='(.*)'$", output.getvalue(), re.M)[1]
        environments = site_env.node_environments({**self.values, "DGPP_NODES": " ".join(nodes),
                                                   "DGPP_NODE_OVERRIDES": printed})
        self.assertEqual([env["DGPP_ROCE_DEVICES"] for env in environments], ["nic1", "nic1", "nic0", "nic0"])
        self.assertEqual([env.get("DGPP_ROCE_PEER_DEVICES") for env in environments],
                         ["3=nic0@3", "0=nic0@3", "3=nic1@3", "0=nic1@3"])

    def test_the_networking_guide_shows_the_settings_discovery_finds(self):
        """The chain and the ring in docs/networking.md carry the settings discovery prints for those cables."""
        guide = (ROOT / "docs/networking.md").read_text()
        shown = [json.loads(line) for line in re.findall(r"^DGPP_NODE_OVERRIDES='(\{\"a\".*)'$", guide, re.M)]
        nodes = ["a", "b", "c", "d"]
        found = []
        for inventories in (self.chain_inventories(), self.ring_inventories()):
            split = discover_roce.peer_devices(inventories, nodes)
            # The guide names a Spark's devices and leaves the GID index to the bus.
            found.append({host: {key: value.replace("nic", "rocep1s0f").replace("@3", "")
                                 for key, value in discover_roce.suggestions(inventories[host], split[host]).items()
                                 if key != "DGPP_ROCE_GID_INDICES"} for host in nodes})
        self.assertEqual(shown, found)

    def test_nodes_behind_a_switch_get_no_peer_devices(self):
        nodes = ["a", "b", "c", "d"]
        inventories = self.chain_inventories()
        for rows in inventories.values():
            for row in rows:
                row["gids"][0]["host_routes"] = []
        self.assertEqual(discover_roce.peer_devices(inventories, nodes), {})
        # Two ports that both claim a peer are not a layout to guess at, and two nodes share one cable.
        inventories = self.chain_inventories()
        inventories["b"][1]["gids"][0]["host_routes"].append("198.51.100.11")
        self.assertNotIn("b", discover_roce.peer_devices(inventories, nodes))
        self.assertEqual(discover_roce.peer_devices(self.chain_inventories(), nodes[:2]), {})
        # Without host routes the report still says why uneven device counts cannot be lanes.
        inventories = self.chain_inventories()
        for rows in inventories.values():
            for row in rows:
                row["gids"][0]["host_routes"] = []
        output = io.StringIO()
        selections = {host: discover_roce.selection(inventories[host], {}) for host in nodes}
        with contextlib.redirect_stdout(output):
            discover_roce.print_report({"inventories": inventories, "selections": selections, "errors": {}}, nodes)
        self.assertIn("different numbers of eligible devices", output.getvalue())

    def test_a_counter_snapshot_names_a_node_it_could_not_read(self):
        # A stand-in ssh: the node "bad" refuses the connection, every other node prints one device.
        tools = self.root / "tools"
        tools.mkdir()
        (tools / "ssh").write_text('#!/bin/bash\ncat > /dev/null\n'
                                   'case "$*" in *@bad\\ *) echo "Host key verification failed." >&2; exit 255 ;; esac\n'
                                   'echo "nic0 xmit_data=12 out_of_sequence=3"\n')
        (tools / "ssh").chmod(0o755)
        self.config.write_text(json.dumps({"model": "org/model", "world_size": 2}))
        env = {**self.env, "PATH": f"{tools}:{self.env['PATH']}"}

        def snapshot(nodes):
            self.env_file.write_text(f'DGPP_NODES="{nodes}"\nDGPP_SSH_USER="tester"\n')
            return subprocess.run(["bash", str(ROOT / "scripts/roce_counters.sh"), "snapshot"], env=env, text=True,
                                  capture_output=True, timeout=30)

        result = snapshot("good fine")
        self.assertEqual((result.returncode, result.stderr), (0, ""))
        self.assertEqual(result.stdout, "good nic0 xmit_data=12 out_of_sequence=3\nfine nic0 xmit_data=12 out_of_sequence=3\n")
        # The nodes that answered are still printed. The one that did not is named, and the exit status says so.
        result = snapshot("bad good")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, "good nic0 xmit_data=12 out_of_sequence=3\n")
        self.assertIn("no counters from bad: ssh tester@bad exited with status 255", result.stderr)

    def test_host_routes_are_read_by_interface(self):
        routes = {"-4": [{"dst": "default", "gateway": "192.0.2.1", "dev": "eth0"},
                         {"dst": "198.51.100.0/24", "dev": "eth_nic0", "scope": "link"},
                         {"dst": "198.51.100.30", "dev": "eth_nic1", "scope": "link"},
                         {"dst": "198.51.100.40", "dev": "eth_nic1", "scope": "link"},
                         {"dst": "203.0.113.9", "gateway": "198.51.100.1", "dev": "eth_nic0"}],
                  "-6": [{"dst": "fe80::1", "dev": "eth_nic0"}, {"dst": "2001:db8::30", "dev": "eth_nic1"}]}
        def ip(argv, **_):
            return subprocess.CompletedProcess(argv, 0, json.dumps(routes[argv[2]]), "")
        with patch.object(cluster_doctor, "command", ip):
            self.assertEqual(cluster_doctor.host_routes(),
                             {"eth_nic1": {"198.51.100.30": "", "198.51.100.40": "", "2001:db8::30": ""}})
        # A route may name its source address, which is how a port with two addresses says which one it means.
        routes["-4"][2]["prefsrc"] = "198.51.100.21"
        with patch.object(cluster_doctor, "command", ip):
            self.assertEqual(cluster_doctor.host_routes()["eth_nic1"]["198.51.100.30"], "198.51.100.21")
        with patch.object(cluster_doctor, "command", side_effect=OSError("no ip")):
            self.assertEqual(cluster_doctor.host_routes(), {})

    def test_a_port_with_two_addresses_takes_the_gid_its_routes_name(self):
        """Cable ports that already carry an address get a second one for the host
        routes, so each has two GIDs. The routes' source picks the GID."""
        nodes = ["a", "b", "c", "d"]
        inventories = self.chain_inventories()
        for rows in inventories.values():
            for row in rows:
                first = row["gids"][0]
                # The older address sits at a lower index and carries no host routes of its own.
                row["gids"] = [{**first, "index": 3, "address": first["address"].replace("198.51.100.", "192.0.2."),
                                "host_routes": []}, {**first, "index": 5}]
        found = discover_roce.peer_devices(inventories, nodes)
        self.assertEqual(found, {"a": {"device": "nic1", "gid": 5, "peers": {}},
                                 "b": {"device": "nic1", "gid": 5, "peers": {"a": ("nic0", 5)}},
                                 "c": {"device": "nic0", "gid": 5, "peers": {"d": ("nic1", 5)}},
                                 "d": {"device": "nic0", "gid": 5, "peers": {}}})
        # An end node may have another eligible device that its routes do not use, such as a software
        # RDMA device. Its suggestion is still the one device and GID the routes name.
        inventories["d"].append({"device": "soft0", "port": "1", "active": True, "usable": True, "gids": [
            {"index": 1, "address": "203.0.113.4", "interface": "soft", "mtu": 1500, "ips": ["203.0.113.4/24"],
             "host_routes": []}]})
        found = discover_roce.peer_devices(inventories, nodes)
        self.assertEqual(discover_roce.suggestions(inventories["d"], found["d"]),
                         {"DGPP_ROCE_DEVICES": "nic0", "DGPP_ROCE_GID_INDICES": "5"})
        inventories["d"].pop()
        # Routes that name no source leave both GIDs of a port claiming the peer, which is not guessed at.
        for rows in inventories.values():
            for row in rows:
                row["gids"][0]["host_routes"] = list(row["gids"][1]["host_routes"])
        self.assertEqual(discover_roce.peer_devices(inventories, nodes), {})

    def test_roce_device_check(self):
        port = self.root / "nic0/ports/1"
        (port / "gid_attrs/types").mkdir(parents=True)
        (port / "gids").mkdir()
        (port / "state").write_text("4: ACTIVE")
        (port / "link_layer").write_text("Ethernet")
        for index, gid in enumerate(("fe80:0000:0000:0000:4ebb:47ff:fe00:0001", "0000:0000:0000:0000:0000:ffff:c000:0201")):
            (port / "gid_attrs/types" / str(index)).write_text("RoCE v2")
            (port / "gids" / str(index)).write_text(gid)
        self.assertEqual(cluster_doctor.roce_device_check("nic0", None, "note", self.root),
                         ("ok", "port 1, routable v2 GIDs: [('1', '0000:0000:0000:0000:0000:ffff:c000:0201')]; note"))
        self.assertEqual(cluster_doctor.roce_device_check("nic0", "1", "note", self.root)[0], "ok")
        self.assertEqual(cluster_doctor.roce_device_check("nic0", "0", "note", self.root)[0], "fail")
        self.assertEqual(cluster_doctor.roce_device_check("nic9", None, "note", self.root),
                         ("fail", "device port 1 is not active Ethernet"))

    def test_paths_are_namespaced(self):
        a = site_env.run_paths(self.config, self.values)
        b = site_env.run_paths(self.root / "other.json", self.values)
        self.assertNotEqual(a["stage_dir"], b["stage_dir"])
        self.assertNotEqual(a["log_dir"], b["log_dir"])
        self.assertEqual(site_env.run_paths(self.config, self.values, "/logs")["log_dir"], "/logs")

    def test_process_record_owns_only_launched_session(self):
        state, log = self.root / "state.json", self.root / "run.log"
        proc = cluster_process.launch(state, ["/bin/sleep", "30"], log, self.root)
        try:
            self.assertEqual(cluster_process.running(state)["pid"], proc.pid)
            with self.assertRaises(ValueError):
                cluster_process.launch(state, ["/bin/sleep", "30"], log, self.root)
            self.assertTrue(cluster_process.send_signal(state, signal.SIGTERM))
            proc.wait(timeout=5)
            self.assertIsNone(cluster_process.running(state))
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()

    def test_stale_identity_never_signals_reused_pid(self):
        state = self.root / "state.json"
        record = cluster_process.identity(os.getpid())
        record["start"] = "different-start"
        state.write_text(json.dumps(record))
        with patch.object(os, "killpg") as kill:
            self.assertFalse(cluster_process.send_signal(state, signal.SIGKILL))
            kill.assert_not_called()

    def test_unrecorded_status_does_not_create_files(self):
        self.assertIsNone(cluster_process.running(self.root / "missing/state.json"))
        self.assertFalse((self.root / "missing").exists())

    def checkpoint(self):
        snapshot = self.root / "models--org--model/snapshots/revision"
        snapshot.mkdir(parents=True)
        for name in ("config.json", "tokenizer.json"):
            (snapshot / name).write_text("{}")
        (snapshot / "chat_template.jinja").write_text("{{ messages }}")
        header = json.dumps({"weight": {"data_offsets": [0, 4], "dtype": "F32", "shape": [1]}}).encode()
        (snapshot / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + bytes(4))
        return snapshot

    def test_complete_checkpoint_and_truncation(self):
        snapshot = self.checkpoint()
        self.assertEqual(cluster_doctor.cached_snapshot("org/model", self.root), snapshot)
        self.assertGreater(cluster_doctor.checkpoint_size(snapshot), 4)
        shard = snapshot / "model.safetensors"
        shard.write_bytes(shard.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "length"):
            cluster_doctor.checkpoint_size(snapshot)

    def test_consolidated_tekken_checkpoint(self):
        snapshot = self.checkpoint()
        (snapshot / "config.json").rename(snapshot / "params.json")
        (snapshot / "tokenizer.json").rename(snapshot / "tekken.json")
        (snapshot / "chat_template.jinja").unlink()
        index = snapshot / "consolidated.safetensors.index.json"
        shard = snapshot / "consolidated-00001-of-00002.safetensors"
        (snapshot / "model.safetensors").rename(shard)
        index.write_text(json.dumps({"weight_map": {"weight": shard.name}}))
        self.assertEqual(cluster_doctor.checkpoint_size(snapshot), shard.stat().st_size)
        index.write_text(json.dumps({"weight_map": {"weight": shard.name, "b": "missing.safetensors"}}))
        with self.assertRaises(FileNotFoundError):
            cluster_doctor.checkpoint_size(snapshot)

    def test_text_assets_under_tokenizer_compat(self):
        # A release that keeps its tokenizer.json and template under
        # tokenizer-compat/ (Qwen4) is a complete checkpoint. The server
        # reads the same two places in the same order.
        snapshot = self.checkpoint()
        compat = snapshot / "tokenizer-compat"
        compat.mkdir()
        for name in ("tokenizer.json", "chat_template.jinja"):
            (snapshot / name).rename(compat / name)
            self.assertEqual(cluster_doctor.checkpoint_text_asset(snapshot, name), compat / name)
        self.assertGreater(cluster_doctor.checkpoint_size(snapshot), 4)
        # The top-level file wins when both exist.
        (snapshot / "tokenizer.json").write_text("[]")
        self.assertEqual(cluster_doctor.checkpoint_text_asset(snapshot, "tokenizer.json"), snapshot / "tokenizer.json")
        with self.assertRaisesRegex(ValueError, "tokenizer.json must contain a JSON object"):
            cluster_doctor.checkpoint_size(snapshot)
        # With neither copy, the error names the top-level path.
        (snapshot / "tokenizer.json").unlink()
        (compat / "tokenizer.json").unlink()
        self.assertEqual(cluster_doctor.checkpoint_text_asset(snapshot, "tokenizer.json"), snapshot / "tokenizer.json")
        with self.assertRaisesRegex(FileNotFoundError, r"revision/tokenizer\.json"):
            cluster_doctor.checkpoint_size(snapshot)
        (compat / "tokenizer.json").write_text("{}")
        (compat / "chat_template.jinja").unlink()
        with self.assertRaisesRegex(ValueError, "missing chat_template.jinja"):
            cluster_doctor.checkpoint_size(snapshot)

    def test_indexed_nested_shards_and_invalid_paths(self):
        snapshot = self.checkpoint()
        (snapshot / "tensors").mkdir()
        shard = snapshot / "tensors/model.safetensors"
        (snapshot / "model.safetensors").rename(shard)
        index = snapshot / "model.safetensors.index.json"
        index.write_text(json.dumps({"weight_map": {"weight": "tensors/model.safetensors"}}))
        self.assertEqual(cluster_doctor.checkpoint_size(snapshot), shard.stat().st_size)
        for name in ("../model.safetensors", "/tmp/model.safetensors", "tensors/../../model.safetensors",
                     "tensors//model.safetensors", "tensors/./model.safetensors", "tensors\\model.safetensors"):
            with self.subTest(name=name):
                index.write_text(json.dumps({"weight_map": {"weight": name}}))
                with self.assertRaisesRegex(ValueError, "invalid shard path"):
                    cluster_doctor.checkpoint_size(snapshot)
        index.write_text(json.dumps({"weight_map": {"weight": "tensors/missing.safetensors"}}))
        with self.assertRaises(FileNotFoundError):
            cluster_doctor.checkpoint_size(snapshot)

    def test_snapshot_ambiguity_and_missing_shard(self):
        snapshot = self.checkpoint()
        (snapshot.parent / "other").mkdir()
        with self.assertRaisesRegex(ValueError, "exactly one"):
            cluster_doctor.cached_snapshot("org/model", self.root)
        ref = snapshot.parent.parent / "refs/main"
        ref.parent.mkdir()
        ref.write_text("revision")
        self.assertEqual(cluster_doctor.cached_snapshot("org/model", self.root), snapshot)
        (snapshot / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"x": "missing.safetensors"}}))
        with self.assertRaises(OSError):
            cluster_doctor.checkpoint_size(snapshot)

    def test_data_preparation_preserves_existing_content(self):
        path = self.root / "dataset"
        prepare_data.write_new(path, b"original")
        prepare_data.write_new(path, b"original")
        with self.assertRaises(ValueError):
            prepare_data.write_new(path, b"different")
        self.assertEqual(path.read_bytes(), b"original")

    def test_unpopulated_sysfs_gid_slots_are_skipped(self):
        port = self.root / "port"
        (port / "gid_attrs/types").mkdir(parents=True)
        (port / "gids").mkdir()
        (port / "gid_attrs/types/0").touch()
        (port / "gid_attrs/types/1").write_text("RoCE v2")
        (port / "gids/1").write_text("0000:0000:0000:0000:0000:ffff:c000:0201")
        read = Path.read_text
        def read_slot(path, *args, **kwargs):
            if path.name == "0":
                raise OSError(22, "Invalid argument")
            return read(path, *args, **kwargs)
        with patch.object(Path, "read_text", read_slot):
            self.assertEqual(cluster_doctor.roce_gids(port), [("1", "0000:0000:0000:0000:0000:ffff:c000:0201")])

    def test_humaneval_acknowledgement_before_network_or_output(self):
        out = self.root / "results"
        result = subprocess.run([sys.executable, str(ROOT / "scripts/serve_eval.py"), "invalid", "1", "--out", str(out)],
                                env=self.env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("--allow-code-execution", result.stderr)
        self.assertFalse(out.exists())

    def test_humaneval_keeps_supplied_helpers_and_imports(self):
        item = dict(entry_point="decode", prompt=(
            "from math import factorial\n"
            "def encode(n):\n    return factorial(n)\n"
            "def decode(n):\n    \"\"\"Return n's factorial.\"\"\"\n"),
            test="def check(candidate):\n    assert candidate(4) == encode(4)\n")
        for code in ("def decode(n):\n    return factorial(n)\n",
                     "    return factorial(n)\n",
                     "    return 1 if n <= 1 else n * decode(n - 1)\n",
                     "from __future__ import annotations\n"
                     "def decode(n: MissingType):\n    return factorial(n)\n"):
            with self.subTest(code=code):
                exec(humaneval_program(item, code), {})
        with self.assertRaises(AssertionError):
            exec(humaneval_program(item, "def decode(n):\n    return 0\n"), {})

    def test_peer_procedures_reject_single_node_before_launch(self):
        for name in ("serve_stop_check.sh", "serve_failure_drill.sh", "serve_soak_run.sh"):
            result = subprocess.run(["bash", str(ROOT / "scripts" / name)], env=self.env,
                                    capture_output=True, text=True, timeout=10)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("requires a world with peers", result.stderr)

    def test_scripts_index_and_setup_document_links(self):
        index = (ROOT / "scripts/README.md").read_text()
        for name in shipped_scripts():
            self.assertIn(f"[{name}]({name})", index)
        for name in ("README.md", "CONTRIBUTING.md", "deploy/README.md", "scripts/README.md", "docs/getting-started.md", "docs/dependencies.md", "docs/networking.md", "docs/testing.md", "docs/operations.md"):
            source = ROOT / name
            for target in re.findall(r"\[[^\]]+\]\(([^)]+)\)", source.read_text()):
                if target.startswith(("http:", "https:", "#")):
                    continue
                filename, _, anchor = target.partition("#")
                destination = source.parent / filename
                self.assertTrue(destination.exists(), f"broken link in {name}: {target}")
                if anchor and destination.suffix == ".md":
                    headings = re.findall(r"^#{1,6} (.+)$", destination.read_text(), re.MULTILINE)
                    anchors = {re.sub(r"[^\w -]", "", heading.lower()).replace(" ", "-") for heading in headings}
                    self.assertIn(anchor, anchors, f"broken heading link in {name}: {target}")

    def test_contributor_cmake_minimum_matches_build(self):
        cmake = (ROOT / "CMakeLists.txt").read_text()
        minimum = re.search(r"cmake_minimum_required\(VERSION ([0-9.]+)\)", cmake).group(1)
        self.assertIn(f"CMake {minimum}+", (ROOT / "CONTRIBUTING.md").read_text())

    def test_deployment_filenames_describe_their_settings(self):
        models = {
            "nvidia/Qwen3.8-Flash-Next-FP4-Local": "qwen-3.8-flash-next-fp4local",
            "HawkBearPig/GLM-5.3-Flash-NVFP4-FP8": "glm-5.3-flash_nvfp4-fp8",
            "HawkBearPig/GLM-5.3-Int4-Int8Mix-RTN-g64": "glm-5.3_int4-int8",
            "HawkBearPig/GLM-5.3-NF4I8-GPTQ-H32-g128": "glm-5.3_nf4i8",
            "HawkBearPig/GLM-5.3-Mixed346-GPTQ-H32-A8-g128": "glm-5.3_mixed346",
            "nvidia/GLM-4.7-NVFP4": "glm-4.7_nvfp4",
            "Qwen/Qwen3.8-Flash-Next-FP8": "qwen-3.8-flash-next_fp8",
            "nvidia/Qwen3.8-Flash-Next-NVFP4": "qwen-3.8-flash-next_nvfp4",
            "RadixArk/Qwen3.8-Flash-Next-NVFP4": "qwen-3.8-flash-next_nvfp4-radixark",
            "deepseek-ai/DeepSeek-V4.1-Flash": "deepseek-v4.1-flash_mxfp4-fp8",
            "deepseek-ai/DeepSeek-V4.1-Flash-1017": "deepseek-v4.1-flash-1017_mxfp4-fp8",
            "deepseek-ai/DeepSeek-V4.1-Flash-1214": "deepseek-v4.1-flash-1214_mxfp4-fp8",
            "Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw": "deepseek-v4.1-flash-1214_exl3-2.8bpw",
            "LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-3.5bpw": "deepseek-v4.1-flash-1017_exl3-3.5bpw",
            "XiaomiMiMo/MiMo-V2.6-Flash-RL": "mimo-v2.6-flash_mxfp4-fp8",
            "deepseek-ai/DeepSeek-V4-Flash-0731": "deepseek-v4-flash_mxfp4-fp8",
            "Saren/Qwen3.8-Flash-Next-W4A16-AutoRound-hybrid-MTP_int4RTN": "qwen-3.8-flash-next_autoround-int4",
            "Qwen/Qwen3.8-27B-FP8": "qwen3.8-27b_fp8",
            "Qwen/Qwen4-35B-A3B-FP8": "qwen4-35b-a3b_fp8",
            "unsloth/Qwen3.8-27B-NVFP4": "qwen3.8-27b_nvfp4",
            "nvidia/Qwen3.5-122B-A10B-NVFP4": "qwen3.5-122b-a10b_nvfp4",
            "local-inference-lab/Qwen3.8-Flash-Next-NVFP4": "qwen-3.8-flash-next_nvfp4-qad",
            "kaushikvira/Qwen3.8-Flash-Next-swift15-nvfp4-dgpp": "qwen-3.8-flash-next_nvfp4-swift15",
            "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-NVFP4": "dory1.0-4b_nvfp4",
            "HawkBearPig/GLM-5.4-EXL3-4.00bpw-v2": "glm-5.4_exl3-4.00bpw-v2",
            "Xylolabs/GLM-5.4-EXL3-3.0bpw": "glm-5.4_exl3-3.0bpw",
            "tencent/Hy4.1-flash": "hy4.1-flash_bf16",
            "RadixArk/Hy4.1-flash-NVFP4": "hy4.1-flash_nvfp4",
            "Xylolabs/Ling-3.3-flash-NVFP4": "ling-3.3-flash_nvfp4",
            "HawkBearPig/flint-FP8-NVFP4": "flint_fp8-nvfp4",
            "MiniMaxAI/MiniMax-M3.1-Flash": "minimax-m3.1-flash_nvfp4-mxfp8",
            "mistralai/NemoChonk-Flash-422B-A24B-Preview": "nemochonk-flash-422b-a24b-preview_mxfp4-bf16",
            "mistralai/NemoChonk-Nano-95B-A7B-Preview": "nemochonk-nano-95b-a7b-preview_mxfp4-mxfp8",
            "meta-models/Muse-Glimmer-1.5-30B-NVFP4": "muse-glimmer-1.5-30b_nvfp4",
            "HawkBearPig/Muse-Glimmer-1.5-30B-NVFP4A16-Hybrid": "muse-glimmer-1.5-30b_nvfp4a16-hybrid",
            "thinkingmachines/Inkling-2-Mini": "inkling-2-mini_nvfp4-mxfp8",
            "HawkBearPig/Ergo-EXL3-3.25bpw": "ergo_exl3-3.25bpw",
            "HawkBearPig/Ergo-EXL3-3.08bpw": "ergo_exl3-3.08bpw",
            "HawkBearPig/Ergo-EXL3-3.08bpw-v2": "ergo_exl3-3.08bpw-v2",
            "HawkBearPig/Ergo-EXL3-3.23bpw": "ergo_exl3-3.23bpw",
            "Jerrith2/Ergo-EXL3-3.79bpw": "ergo_exl3-3.79bpw",
        }
        # Families without a supported draft path: their templates run
        # plain (the spec keys are refused by name at boot, not merely off) —
        # docs/dory_plan.md D4 for the Dory1.0-4B one, and the families
        # without a draft head (2026-10-22) keep MTP off the same way.
        draftless_models = {"HawkBearPig/GLM-5.4-EXL3-4.00bpw-v2",
                            "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-NVFP4",
                            "HawkBearPig/flint-FP8-NVFP4",
                            "HawkBearPig/Ergo-EXL3-3.25bpw",
                            "HawkBearPig/Ergo-EXL3-3.08bpw",
                            "HawkBearPig/Ergo-EXL3-3.08bpw-v2",
                            "HawkBearPig/Ergo-EXL3-3.23bpw",
                            "Jerrith2/Ergo-EXL3-3.79bpw"}
        values = {**site_env.DEFAULTS, "DGPP_NODES": "head peer1 peer2 peer3 peer4 peer5", "DGPP_SSH_USER": "ops"}
        templates = list((ROOT / "deploy").glob("*.example.json"))
        self.assertTrue(templates)
        index = (ROOT / "deploy/README.md").read_text()
        # One template per model, quant and world (2026-09-14): every template
        # enables the decode graph, with the measured draft or plain default.
        # A DFlash2-drafter variant
        # (2026-10-01): it names engine.dflash_model instead of MTP, the
        # drafter replacing the MTP draft one-for-one, its block proposal
        # recorded in the graph step (2026-10-05; the eager engine is the
        # recipe without decode_graph); the shapes a template does not
        # name are boot knobs, listed in the catalogue.
        seen = set()
        for path in templates:
            with self.subTest(path=path.name):
                cfg = json.loads(path.read_text())
                engine = cfg["engine"]
                if cfg["model"] == "mistralai/NemoChonk-Flash-422B-A24B-Preview":
                    self.assertIn(cfg["world_size"], (3, 4))
                    self.assertEqual((engine["activations"], engine["kv_dtype"]), ("native", "fp8"))
                    self.assertEqual(engine["bf16_weights"], "bf12+bf16")
                    self.assertEqual(engine["prefill_initial_tokens"], 1024)
                    self.assertEqual(engine["max_concurrency"], 8)
                    fast = path.name.endswith("_w4_fast.example.json")
                    for flag in ("nemochonk_prefill_wy", "nemochonk_prefill_mxfp8"):
                        self.assertIs(engine.get(flag, False), fast)
                    if cfg["world_size"] == 3:
                        self.assertEqual(engine["prefill_idle_initial_tokens"], 4096)
                        self.assertEqual(engine["mtp_depth"], 3)
                        self.assertNotIn("bulk_pace_gbps", engine)
                        self.assertEqual(engine["kv_capacity"], 262144)
                    else:
                        for key in ("prefill_chunk_tokens", "prefill_idle_initial_tokens",
                                    "prefill_idle_floor_tokens", "prefill_idle_budget_tokens"):
                            self.assertEqual(engine[key], 16384)
                        self.assertIs(engine["nemochonk_prefill_checkpoint"], True)
                        self.assertEqual(engine["mtp_depth"], 7)
                        self.assertTrue(engine["mtp_schedule"] and engine["mtp_schedule_adapt"]
                                        and engine["mtp_schedule_per_request"])
                        self.assertEqual(engine["admission_gather_ms"], 6)
                        self.assertEqual(cfg["http"]["stream_flush"], "wake")
                        if fast:
                            standard = path.with_name(path.name.replace("_fast.", "."))
                            expected = json.loads(standard.read_text())
                            expected["engine"].update(nemochonk_prefill_wy=True, nemochonk_prefill_mxfp8=True)
                            self.assertEqual(cfg, expected)
                        self.assertEqual(engine["bulk_pace_gbps"], 28.0)
                        self.assertEqual(engine["decode_gap_target_ms"], 800)
                        self.assertEqual(engine["kv_capacity"], 1048576)
                if cfg["model"] in ("tencent/Hy4.1-flash", "RadixArk/Hy4.1-flash-NVFP4"):
                    if cfg["model"] == "tencent/Hy4.1-flash":
                        self.assertEqual(cfg["world_size"], 4)
                    else:
                        self.assertIn(cfg["world_size"], (1, 2, 4))
                        self.assertEqual(engine.get("ngram_table", "resident"),
                                         "mmap" if cfg["world_size"] == 1 else "resident")
                    self.assertEqual(engine["bf16_weights"], "bf12")
                    self.assertEqual(engine["kv_dtype"], "bf16")
                    self.assertTrue(engine["mtp_schedule"] and engine["mtp_schedule_per_request"])
                    self.assertEqual(engine["mtp_schedule_min_depth"], 0)
                    self.assertLessEqual(engine["max_concurrency"] * (1 + engine["mtp_depth"]), 32)
                drafter = bool(engine.get("dflash_model"))
                if cfg["model"] == "Xylolabs/Ling-3.3-flash-NVFP4":
                    self.assertEqual(cfg["world_size"], 4)
                    self.assertEqual(path.name, "cluster_ling-3.3-flash_nvfp4_w4_dspark.example.json")
                    self.assertEqual(engine["dflash_model"], "inclusionAI/Ling-3.3-flash-dspark")
                    self.assertTrue(engine["mtp_schedule"])
                    self.assertEqual(engine["mtp_schedule_min_depth"], 0)
                    self.assertEqual(engine["mtp_schedule_options"], 3)
                if models.get(cfg["model"], "").startswith("glm-5.4_"):
                    self.assertEqual(engine["max_concurrency"], 8)
                    self.assertGreater(engine["kv_capacity"], 8 * engine["default_max_tokens"])
                    self.assertEqual(drafter, cfg["model"].startswith("Xylolabs/") or
                                     path.name.endswith("_dflash2.example.json"))
                    if drafter:
                        self.assertEqual(engine["dflash_model"], "RedHatAI/GLM-5.4-DFlash2")
                        self.assertTrue(engine["mtp_schedule"])
                        self.assertEqual(engine["mtp_schedule_min_depth"], 1)
                if drafter:
                    self.assertFalse(engine["mtp"], "a drafter template replaces MTP, not both")
                    self.assertTrue(engine["decode_graph"], "the drafter's block proposal is recorded in the graph step")
                elif cfg["model"] in draftless_models:
                    self.assertFalse(engine.get("mtp", False), "the plain template disables MTP")
                    self.assertTrue(engine["decode_graph"])
                else:
                    self.assertTrue(engine["mtp"], "this family's template enables MTP (plain is --no-mtp)")
                    self.assertTrue(engine["decode_graph"])
                # The name is the shape: cluster_<model>_<quant>_w<n>, with an
                # optional trailing _<variant> for a template that deviates from
                # that shape in a documented setting (GLM-5.4 DFlash2 or the Qwen
                # 512K YaRN ramp) instead of in its size. A base shape stays
                # unique, and a variant may repeat one only with its suffix;
                # deploy/README.md lists these variants. GLM-5.4's
                # plain reference and scheduled DFlash2 share a base.
                shape = re.fullmatch(
                    rf"cluster_{re.escape(models[cfg['model']])}_w([0-9]+)(_[a-z0-9]+)?",
                    path.name.removesuffix(".example.json"))
                self.assertIsNotNone(
                    shape, f"a template is named cluster_<model>_<quant>_w<n>[_variant]: {path.name}")
                self.assertEqual(int(shape.group(1)), cfg["world_size"],
                                 "the world size in the name is the JSON's")
                stem = f"cluster_{models[cfg['model']]}_w{cfg['world_size']}{shape.group(2) or ''}"
                self.assertNotIn(stem, seen, "one template per model, quant, world and variant")
                seen.add(stem)
                self.assertEqual(path.name, stem + ".example.json")
                self.assertIn(f"]({path.name})", index)
                resolved = site_env.resolve_config(path, values)
                self.assertEqual(len(resolved["nodes"]), cfg["world_size"])
                self.assertEqual(resolved["engine"], engine)
        self.assertIn("cluster_ling-3.3-flash_nvfp4_w4_dspark", seen)
        self.assertIn("cluster_nemochonk-flash-422b-a24b-preview_mxfp4-bf16_w3", seen)
        self.assertIn("cluster_nemochonk-flash-422b-a24b-preview_mxfp4-bf16_w4", seen)
        self.assertIn("cluster_nemochonk-flash-422b-a24b-preview_mxfp4-bf16_w4_fast", seen)

    def cluster(self):
        module = runpy.run_path(str(ROOT / "scripts/dgpp-cluster"))
        with patch.dict(os.environ, self.env, clear=True):
            return module["Cluster"](argparse.Namespace(config=str(self.config), log_dir=str(self.root / "logs"), knobs=""))

    def test_failed_preflight_does_not_stage_or_signal(self):
        cluster = self.cluster()
        with patch.object(cluster_doctor, "check_cluster", return_value=1), patch.object(cluster, "stage") as stage, patch.object(cluster, "signal_rank") as stop:
            self.assertEqual(cluster.up(), 1)
            stage.assert_not_called()
            stop.assert_not_called()

    def test_existing_deployment_refused_before_staging(self):
        cluster = self.cluster()
        with patch.object(cluster, "head_pid", return_value=123), patch.object(cluster, "stage") as stage:
            with self.assertRaisesRegex(ValueError, "already running"):
                cluster.up()
            stage.assert_not_called()

    def test_start_failure_cleans_recorded_head(self):
        cluster = self.cluster()
        cluster.skip_preflight = True
        with patch.object(cluster, "stage", return_value=True), patch.object(cluster, "start_ranks", side_effect=RuntimeError("failed")), patch.object(cluster, "signal_rank") as stop:
            with self.assertRaisesRegex(RuntimeError, "failed"):
                cluster.up()
            stop.assert_called_once_with(0, "KILL")


if __name__ == "__main__":
    unittest.main()
