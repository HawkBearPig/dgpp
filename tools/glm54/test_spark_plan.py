"""Offline checks for the FP32 path and four-way placement assumptions."""

import unittest

import torch
import torch.nn.functional as F
from loop_math import blend, gate
from spark_plan import RECIPES, estimate, widths


class SparkTest(unittest.TestCase):
    def test_fp32(self):
        gen = torch.Generator().manual_seed(54)

        def sample(*shape):
            return torch.randn(shape, generator=gen, dtype=torch.bfloat16)

        h, y, w, b = sample(7, 6144), sample(7, 6144), sample(1, 6144), sample(1)
        for mode in ["native", "fp32"]:
            beta = gate(h, w, b, mode)
            a, z, p, q = (v.float() if mode == "fp32" else v for v in (h, y, w, b))
            oracle = F.linear(F.rms_norm(a, (6144,)), p, q).sigmoid()
            self.assertEqual(beta.dtype, oracle.dtype)
            self.assertTrue(torch.equal(beta, oracle))
            self.assertTrue(
                torch.equal(blend(h, y, beta, mode), (a + oracle * (z - a)).bfloat16())
            )

    def test_layout(self):
        native = {"replicate": 3146964480, "shard": 35367467008, "gate": 24580}
        for name in RECIPES:
            recipe = widths(name)
            costs = [
                sum(2 * a + b for layer in recipe.values() for a, b in layer[rank::4])
                for rank in range(4)
            ]
            self.assertEqual(len(set(costs)), 1)
            self.assertTrue(
                all(
                    k in (2.5, 3, 3.5, 4, 5)
                    for layer in recipe.values()
                    for pair in layer
                    for k in pair
                )
            )
            plan = estimate(native, name)
            self.assertAlmostEqual(plan["rank_cache_gib"], 13.8068771362)
            self.assertEqual(plan["fits"], name in ("xy", "balanced", "compact"))
        self.assertAlmostEqual(estimate(native, "balanced")["rank_gib"], 107.2622227743)

    def test_ranked_down(self):
        recipe = widths("balanced", {str(i): list(range(256)) for i in range(3, 78)})
        self.assertEqual(recipe["26"], [[4, 4]] * 128 + [[4, 5]] * 128)
        self.assertEqual(recipe["72"], recipe["26"])
        self.assertEqual(recipe["54"], [[3.5, 4]] * 256)
        self.assertEqual(widths("xy")["3"][0], [2.5, 3.5])
        self.assertEqual(widths("xy")["53"][0], [3, 3.5])


if __name__ == "__main__":
    unittest.main()
