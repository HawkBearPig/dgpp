"""Checks for local losses and correction cost without loading model weights."""

import unittest

import torch
from distill_objective import adjust, losses


class ObjectiveTest(unittest.TestCase):
    def test_membership(self):
        a = torch.ones(3, 20)
        scores = torch.arange(12, dtype=torch.float32)[None].repeat(3, 1) / 12
        route, attn, miss = losses(a, scores, scores.new_ones(a.shape), scores)
        self.assertEqual((float(route), float(attn), int(miss)), (0.0, 0.0, 0))
        pred = scores.clone()
        pred[1, [3, 4]] = pred[1, [4, 3]]
        pred.requires_grad_()
        route, attn, miss = losses(a * 2, pred, a, scores)
        self.assertEqual(int(miss), 1)
        self.assertEqual(float(attn), 1)
        route.backward()
        self.assertGreater(float(pred.grad[1, 3]), 0)
        self.assertLess(float(pred.grad[1, 4]), 0)

    def test_bf16_roundtrip(self):
        g = torch.Generator().manual_seed(54)
        y = torch.randn(8, 48, dtype=torch.bfloat16, generator=g)
        z = torch.randn(8, 20, dtype=torch.bfloat16, generator=g)
        p = {
            "gain": torch.zeros(48, requires_grad=True),
            "left": torch.randn(20, 8, generator=g, requires_grad=True),
            "right": torch.zeros(8, 48, requires_grad=True),
        }
        actual = adjust(z, y, p)
        self.assertTrue(torch.equal(actual, y))
        actual.float().square().mean().backward()
        for k in ("gain", "right"):
            self.assertGreater(float(p[k].grad.norm()), 0)
        self.assertTrue(
            torch.equal(y, adjust(z, y, {k: v.bfloat16() for k, v in p.items()}))
        )


if __name__ == "__main__":
    unittest.main()
