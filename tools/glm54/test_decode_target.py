"""Cross-check against the original four-bit safetensors header inventory."""

import unittest

from decode_target import PLANS, projections, rate, threshold, weight_gb


class TrafficTest(unittest.TestCase):
    def test_headers(self):
        for k, v in {
            "query": 1778384896,
            "output": 5335154688,
            "latent": 3417833472,
            "kv": 778043392,
            "shared": 1944059904,
        }.items():
            self.assertEqual(2 * projections()[k], v)
        self.assertAlmostEqual(weight_gb(8, bits=16), 18.682340976)

    def test_target(self):
        for plan in PLANS.values():
            self.assertLess(weight_gb(8, **plan), weight_gb(8, bits=16) / 2)
        self.assertAlmostEqual(threshold(4, rate(4, 0.9)), 0.9)
        self.assertIsNone(threshold(4, 4.1))
