"""Offline checks for calibration-only ridge factors and per-Spark allocation costs."""

import unittest

import torch
from prop_fit import reduced_rank
from prop_report import budget


class PropagationTest(unittest.TestCase):
    def test_ridge(self):
        gen = torch.Generator().manual_seed(54)
        x = torch.randn(128, 12, generator=gen)
        y = torch.randn(128, 16, generator=gen)
        w = torch.rand(128, generator=gen)
        a, b = reduced_rank(x, y, w, 12)
        self.assertEqual(a.dtype, torch.bfloat16)
        self.assertEqual(b.dtype, torch.bfloat16)
        gram = (x * w[:, None]).T @ (x * w[:, None])
        penalty = gram.diagonal().mean() * 0.02
        rhs = (x * w[:, None]).T @ (y * w[:, None])
        exact = torch.linalg.solve(gram + torch.eye(12) * penalty, rhs)
        self.assertLess(
            float((a.float() @ b.float() - exact).norm() / exact.norm()), 0.005
        )

        def loss(k):
            u = a[:, :k].float() @ b[:k].float()
            return (
                (x @ u - y) * w[:, None]
            ).square().sum() + penalty * u.square().sum()

        self.assertLess(loss(12), loss(8))
        self.assertLess(loss(8), loss(0))

    def test_cost(self):
        costs = budget({"replicate": 3146964480, "shard": 35367467008, "gate": 24580})
        self.assertEqual(costs["r16"]["extra_gib_per_spark"], 0.4375)
        self.assertTrue(costs["q6x8-5first"]["fits"])
        self.assertFalse(costs["q6x8-4first"]["fits"])
        self.assertTrue(costs["q8x4-5first"]["fits"])
        self.assertFalse(costs["q8x8-5first"]["fits"])


if __name__ == "__main__":
    unittest.main()
