import unittest

from decode_target import projections
from projection_plans import (
    PLANS,
    distribution,
    kind,
    layout,
    lossless,
    verify_six,
    width,
)
from projection_report import TARGETS, interval, thinking_only


class ProjectionTest(unittest.TestCase):
    def test_assignment(self):
        for key in (
            "mlp.experts.0.down_proj.weight",
            "mlp.gate.weight",
            "mlp.experts.gate_up_proj",
            "self_attn.kv_a_layernorm.weight",
        ):
            self.assertIsNone(kind(key))
        for suffix, expected in [
            ("q_b_proj", "query"),
            ("indexer.wq_b", "index"),
            ("kv_a_proj_with_mqa", "latent"),
            ("kv_b_proj", "kv"),
            ("o_proj", "output"),
        ]:
            self.assertEqual(kind("self_attn." + suffix + ".weight"), expected)
        self.assertEqual(kind("mlp.shared_experts.down_proj.weight"), "shared")
        self.assertEqual(kind("mlp.down_proj.weight"), "dense")

    def test_bytes(self):
        for arm, plan in PLANS.items():
            total = (
                3264000 + 49160 + 12288 + 103 * 8 * (6144 * 2048 * 3 // 2 + 36872) // 4
            )
            for k, n in projections().items():
                if k == "latent" and plan.get("split"):
                    n //= 4
                bits = width(arm, k) if k != "router" else 16
                total += n * 2 if bits == 16 else n // 128 * (16 * bits + 2)
            self.assertAlmostEqual(total / 2**30, layout(arm)["weight_GiB"])
            self.assertAlmostEqual(
                distribution(arm, False, False)["total"], layout(arm)["with_scan_GiB"]
            )
        self.assertAlmostEqual(layout("base")["weight_GB"], 18.685666424)
        self.assertLess(distribution("rotated7")["total"], 10)
        self.assertLess(layout("lean")["with_scan_GB"], 10)
        self.assertEqual(distribution("six")["extra_gathers"], 230)

    def test_lossless(self):
        inv = {}
        for i in range(4):
            for name, n in [("router", 324009984), ("split_index", 129368064)]:
                inv[f"{name}-{i}"] = {
                    "raw": n,
                    "packed": n * 3 // 4 + i,
                    "resident_saving": 100,
                }
        diff = (
            distribution("rotated", False)["total"] - lossless("rotated", inv)["total"]
        )
        self.assertAlmostEqual(diff * 2**30, (324009984 + 129368064) // 4 - 6)
        for name in ("lean", "rotated7"):
            diff = distribution(name, False)["total"] - lossless(name, inv)["total"]
            self.assertAlmostEqual(diff * 2**30, 324009984 // 4 - 3)
        fused = verify_six("rotated", True, inventory=inv)
        separate = verify_six("rotated", False, inventory=inv)
        self.assertAlmostEqual(separate["target_GiB"] - fused["target_GiB"], 5 * 1.3125)
        self.assertLess(fused["accept"], separate["accept"])

    def test_targets(self):
        self.assertTrue(
            {"reasoning", "answer", "calls", "intact-answer", "swe"} <= TARGETS
        )
        self.assertTrue(
            TARGETS.isdisjoint({"fresh", "observation", "intact-observation", "wiki"})
        )

    def test_thinking_subset(self):
        report = {"rows": [[0, 10, 1, 2, 5, 3], [1, 20, 3, 7, 4, 8]]}
        counts = {"0": {"thinking": 10}, "1": {"unknown": 5, "thinking": 15}}
        self.assertEqual(thinking_only(report, counts)["tokens"], 10)
        counts["0"] = {"empty": 10}
        self.assertIsNone(thinking_only(report, counts))
        counts["0"] = {"empty": 11}
        with self.assertRaises(ValueError):
            thinking_only(report, counts)

    def test_pairing(self):
        a = {"rows": [[1, 10, 1, 2, 5, 3], [2, 20, 3, 7, 4, 8]]}
        b = {"rows": [[1, 10, 2, 3, 5, 8], [2, 20, 5, 7, 4, 8]]}
        for d in interval(a, b):
            self.assertAlmostEqual(d, 0.1)
        b["rows"].reverse()
        with self.assertRaises(ValueError):
            interval(a, b)
