import unittest

import torch
from build_mix import shingles
from mix_holdout import mask_overlap
from mix_score import calls, summarize


class TestMix(unittest.TestCase):
    def test_full_call(self):
        ids = torch.tensor([154844, 154843, 3, 4, 154844, 154843, 6])
        a = torch.ones(7, 2, dtype=torch.bool)
        a[1, 0] = False
        a[3, 1] = False
        keep = torch.ones(7, dtype=torch.bool)
        self.assertEqual(calls(ids, keep, a), [[1, 1, 0, 0, 0]])
        keep[2] = False
        self.assertEqual(calls(ids, keep, a), [])

    def test_overlap(self):
        t = torch.arange(128)
        actual = mask_overlap(t, shingles(t[1:49]) | shingles(t[68:]))
        self.assertTrue(torch.equal(actual, ((t >= 1) & (t < 49)) | (t >= 68)))

    def test_summary(self):
        z = torch.tensor(
            [
                [0, 1, 1, 0, 0, 2, 1, 0],
                [0, 1, 1, 1, 0, 2, 1, 0],
                [0, 0, 2, 0, 0, 4, 0, 0],
            ],
            dtype=torch.float64,
        )
        result = summarize([z[:2], z[2:]])
        self.assertEqual(result["original"]["confident"], 1)
        self.assertEqual(result["v2"]["tail"], 4)
        self.assertAlmostEqual(result["v2"]["top1"], 2 / 3)
        self.assertEqual(result["ci"], [100.0, 100.0])
