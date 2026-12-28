"""Check physical visit accounting and speed sensitivity."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

try:
    import numpy as np
except ImportError:
    np = None
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import glm_loop_packs as packs


@unittest.skipIf(np is None, "requires numpy")
class PackTests(unittest.TestCase):
    def test_shared_visits_and_repeated_rows(self):
        ids = np.tile(np.arange(8), (103, 4, 1))
        ids[51, 3, 7] = 8
        n, counts = packs.histogram([SimpleNamespace(ids=ids)])
        self.assertEqual(n, 1)
        self.assertEqual(counts.sum(), 103 * 8 + 1)
        self.assertEqual(counts[26, 8], 1)
        self.assertEqual(counts[26, 7], 2)
        self.assertEqual(counts[53, 7], 2)
        self.assertEqual(counts[54, 7], 1)

    def test_bandwidth_and_acceptance_break_even(self):
        rate, bw, needed = packs.sensitivity(15, 20, 4, 32, 200)
        self.assertAlmostEqual(rate, 40)
        self.assertAlmostEqual(bw, 150)
        self.assertAlmostEqual(needed, 3.2)
        with self.assertRaises(ValueError):
            packs.sensitivity(15, 20, 4, 32, 100)
