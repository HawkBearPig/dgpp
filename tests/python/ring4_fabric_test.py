"""The plan and settings of scripts/ring4_fabric.py, without a fabric."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import ring4_fabric as ring4  # noqa: E402
import site_env  # noqa: E402

FUNCTIONS = ("0000:01:00", "0002:01:00")  # one PCI device for each lane


def example():
    """Four nodes cabled 0 - 1 - 2 - 3 - 0. Port 0 leads to the next node, port 1 to the previous one."""
    nodes, inventories = [], []
    for rank in range(4):
        after, before = (rank + 1) % 4, (rank + 3) % 4
        node = {"name": f"n{rank}", "rank": rank, "management_ip": f"192.0.2.{rank + 1}",
                "roce_peer_hcas": {str(after): ["a0", "b0"], str(before): ["a1", "b1"]}, "roce_subnets": {}}
        ports = {}
        for lane, name in enumerate("ab"):
            for port, cable in ((0, rank), (1, before)):
                device = f"{name}{port}"
                node["roce_subnets"][device] = f"10.{cable}.{lane}.0/24"
                ports[device] = {"netdev": f"eth_{device}", "pci": f"{FUNCTIONS[lane]}.{port}",
                                 "mac": f"02:00:00:0{rank}:0{lane}:0{port}", "mtu": 9000, "up": True,
                                 "address": f"10.{cable}.{lane}.{rank + 1}", "gid": 3, "hw_tc": True, "mode": "legacy",
                                 "hairpin_num_queues": 4, "hairpin_queue_size": 8192}
        nodes.append(node)
        inventories.append(ports)
    return {"nodes": nodes}, inventories


class Ring4Fabric(unittest.TestCase):
    def setUp(self):
        self.map, self.inventories = example()
        self.nodes = ring4.ring_nodes(self.map)

    def owner(self, field, value):
        return next((rank, device) for rank, ports in enumerate(self.inventories)
                    for device, port in ports.items() if port[field] == value)

    def test_every_opposite_route_is_carried_end_to_end(self):
        plan = ring4.build_plan(self.nodes, self.inventories)
        seen = set()
        for rank in range(4):
            self.assertEqual([len(plan[rank][key]) for key in ("routes", "marks", "rules")], [2, 2, 2])
            for lane, (route, (device, source, target)) in enumerate(zip(plan[rank]["routes"], plan[rank]["marks"])):
                target_rank, target_device = self.owner("address", target)
                self.assertEqual((route[0], route[-1], target_rank), (target + "/32", source, (rank + 2) % 4))
                self.assertEqual(self.owner("address", source), (rank, device))
                # The next hop shares the source's cable, and is the node whose rule takes the frame.
                between, entry = self.owner("address", route[2])
                self.assertEqual(source.rpartition(".")[0], route[2].rpartition(".")[0])
                rule, = [r for r in plan[between]["rules"] if (r["from"], r["lane"]) == (rank, lane)]
                ports = self.inventories[between]
                self.assertEqual(rule["dev"], ports[entry]["netdev"])
                self.assertEqual(rule["match"], ["src_mac", self.inventories[rank][device]["mac"], "dst_mac", ports[entry]["mac"]])
                self.assertIn(self.inventories[target_rank][target_device]["mac"], rule["action"])
                leave = next(d for d, p in ports.items() if p["netdev"] == rule["action"][-1])
                # Out of the other port of the same card, onto the target's cable.
                self.assertEqual(ports[leave]["pci"][:-2], ports[entry]["pci"][:-2])
                self.assertNotEqual(leave, entry)
                self.assertEqual(ports[leave]["address"].rpartition(".")[0], target.rpartition(".")[0])
                seen.add((rank, lane, between))
        # The two lanes take the two ways round, and both ends of a pair agree.
        for rank in range(4):
            ways = {lane: between for r, lane, between in seen if r == rank}
            self.assertEqual(set(ways.values()), {(rank + 1) % 4, (rank + 3) % 4})
            self.assertEqual(ways, {lane: between for r, lane, between in seen if r == (rank + 2) % 4})
        preferences = [(r["dev"], r["pref"]) for rank in range(4) for r in plan[rank]["rules"]]
        self.assertEqual(len({pref for _, pref in preferences}), 8)

    def test_every_cable_carries_the_same_load(self):
        load = {}
        for rank in range(4):
            for lane in range(2):
                for peer in ((rank + 1) % 4, (rank + 3) % 4):
                    load[rank, peer] = load.get((rank, peer), 0) + 1
                between, far = ring4.middle(rank, lane), (rank + 2) % 4
                for hop in ((rank, between), (between, far)):
                    load[hop] = load.get(hop, 0) + 1
        self.assertEqual(set(load.values()), {4})
        self.assertEqual(len(load), 8)

    def test_the_launcher_takes_the_settings(self):
        values = {**ring4.settings(self.nodes, self.inventories), "DGPP_SSH_USER": "tester"}
        environments = site_env.node_environments(values, values["DGPP_NODES"].split())
        self.assertEqual(environments[0]["DGPP_ROCE_DEVICES"], "a0 b0")
        self.assertEqual([env["DGPP_ROCE_PEER_DEVICES"] for env in environments],
                         ["2=a0@3,b1@3 3=a1@3,b1@3", "3=a0@3,b1@3 0=a1@3,b1@3",
                          "0=a1@3,b0@3 1=a1@3,b1@3", "1=a1@3,b0@3 2=a1@3,b1@3"])
        # Each queue pair's two devices must sit on routes that meet: the same way round on each lane.
        for rank, env in enumerate(environments):
            ways = dict(entry.split("=") for entry in env["DGPP_ROCE_PEER_DEVICES"].split())
            for lane, way in enumerate(ways[str((rank + 2) % 4)].split(",")):
                between = ring4.middle(rank, lane)
                self.assertEqual(way.split("@")[0], self.nodes[rank]["roce_peer_hcas"][str(between)][lane])

    def test_a_map_that_is_not_a_ring_is_refused(self):
        def broken(change):
            ring = copy.deepcopy(self.map)
            change(ring["nodes"])
            with self.assertRaises(ValueError) as caught:
                ring4.ring_nodes(ring)
            return str(caught.exception)

        self.assertIn("ranks 0 to 3", broken(lambda nodes: nodes.pop()))
        self.assertIn("two neighbours", broken(lambda nodes: nodes[0].update(roce_peer_hcas={"1": ["a0", "b0"], "2": ["a1", "b1"]})))
        self.assertIn("two different devices", broken(lambda nodes: nodes[2]["roce_peer_hcas"].update({"3": ["a0"]})))
        self.assertIn("two subnets", broken(lambda nodes: nodes[1]["roce_peer_hcas"]["2"].reverse()))

    def test_unready_ports_are_named(self):
        self.assertEqual(ring4.problems(self.nodes[0], self.inventories[0]), [])
        for change, text in (({"up": False}, "link must be up"), ({"mtu": 1500}, "MTU"), ({"address": None}, "IPv4 address"),
                             ({"gid": None}, "GID"), ({"hw_tc": False}, "hw-tc-offload on"), ({"mode": "switchdev"}, "legacy"),
                             ({"pci": "0004:01:00.0"}, "cannot forward")):
            ports = copy.deepcopy(self.inventories[0])
            ports["a0"].update(change)
            with self.subTest(change=change):
                self.assertIn(text, "\n".join(ring4.problems(self.nodes[0], ports)))
        self.assertIn("no such", "".join(ring4.problems(self.nodes[0], {**self.inventories[0], "a0": {"error": "no such RDMA device"}})))

    def test_the_plan_is_plain_data(self):
        plan = ring4.build_plan(self.nodes, self.inventories)
        self.assertEqual(json.loads(json.dumps(plan[1])), plan[1])


class Cleanup(unittest.TestCase):
    def setUp(self):
        topology, inventories = example()
        self.plan = ring4.build_plan(ring4.ring_nodes(topology), inventories)[0]
        self.owned = {"routes": [], "rules": [], "clsact": []}
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = Path(tmp.name)
        (home / "plan.json").write_text(json.dumps(self.plan))
        state = patch.multiple(ring4, HOME=home, LOCK=home / "lock", OWNED=home / "owned")
        state.start()
        self.addCleanup(state.stop)

    @patch.object(ring4, "run")
    def test_conflict_and_stop_post_leave_existing_networking_alone(self, run):
        pref = self.plan["rules"][1]["pref"]
        for conflict in ("route", "rule"):
            def show(cmd):
                if cmd[0] == "ip":
                    return "existing" if conflict == "route" else ""
                return json.dumps([{"pref": pref}])
            run.side_effect = show
            with self.assertRaisesRegex(ValueError, "already"):
                ring4.install(self.plan, self.owned)
            ring4.clean(self.owned)
            self.assertEqual(ring4.main(["clean"]), 0)
            self.assertFalse(ring4.OWNED.exists())
            self.assertTrue(all("show" in call.args[0] for call in run.call_args_list))

    @patch.object(ring4, "run")
    def test_failed_offload_removes_only_the_filter_that_was_added(self, run):
        def state(cmd):
            if cmd[0] == "ip":
                return ""
            if "qdisc" in cmd:
                return '[{"kind":"clsact"}]'
            if "show" in cmd:
                return json.dumps([{"pref": r["pref"], "kind": "flower", "options": {"handle": r["handle"]}}
                                   for r in self.owned["rules"]])
            return ""
        run.side_effect = state
        with self.assertRaisesRegex(ValueError, "did not take"):
            ring4.install(self.plan, self.owned)
        rule, = self.owned["rules"]
        self.assertEqual(json.loads(ring4.OWNED.read_text()), self.owned)
        for _ in range(2):
            self.assertEqual(ring4.main(["clean"]), 0)
        deletes = [c.args[0] for c in run.call_args_list if "del" in c.args[0]]
        self.assertEqual(deletes, [ring4.rule_command("del", rule)])
        self.assertEqual(deletes[0][-3:], ["handle", str(rule["handle"]), "flower"])
        self.assertFalse(ring4.OWNED.exists())

    @patch.object(ring4, "run")
    def test_replacements_survive_and_a_failed_delete_can_be_retried(self, run):
        route, other = (entry + ["metric", "13"] for entry in self.plan["routes"])
        rule = dict(self.plan["rules"][0], handle=14)
        self.owned.update(routes=[route, other], rules=[rule], clsact=[rule["dev"]])
        ring4.save_owned(self.owned)

        def state(cmd):
            if cmd[0] == "ip" and "show" in cmd:
                entry = route if cmd[-1] == route[0] else other
                return json.dumps([{"gateway": entry[2], "dev": entry[4], "prefsrc": entry[6],
                                    "metric": 13 if entry == route else 42}])
            if "qdisc" in cmd:
                return '[{"kind":"clsact"}]'
            if "show" in cmd:
                return json.dumps([{"pref": rule["pref"], "kind": "flower", "options": {"handle": 45}}])
            if cmd == ["ip", "route", "del", *route]:
                raise ValueError("busy")
            self.fail(f"unexpected deletion {cmd}")

        run.side_effect = state
        with self.assertRaisesRegex(ValueError, "busy"):
            ring4.main(["clean"])
        self.assertEqual(json.loads(ring4.OWNED.read_text()), {"routes": [route], "rules": [], "clsact": []})
        run.side_effect = lambda cmd: "" if "del" in cmd else state(cmd)
        self.assertEqual(ring4.main(["clean"]), 0)
        run.assert_called_with(["ip", "route", "del", *route])
        self.assertFalse(ring4.OWNED.exists())


if __name__ == "__main__":
    unittest.main()
