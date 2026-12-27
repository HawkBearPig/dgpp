"""Offline checks for the GLM-5.4 route cost model."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import glm_loop_verify as verify


def chunk(stride):
    rows = " ".join(str(i * stride + j) for i in range(8) for j in range(8))
    return verify.read_chunk("8" + (" " + rows) * 103, 8)


class VerifyTest(unittest.TestCase):
    def test_reuse(self):
        identical, distinct = chunk(0), chunk(8)
        self.assertEqual(verify.unions([identical], 8), 8)
        self.assertEqual(verify.unions([distinct], 8), 64)
        self.assertEqual(verify.unions([identical, distinct], 4), 20)
        self.assertEqual(verify.unions([chunk(1)], 4), 11)

    def test_bad_routes(self):
        for data in ["8 0", "8" + " 0" * (8 * 824), "8" + " 256" * (8 * 824)]:
            with self.assertRaises(ValueError):
                verify.read_chunk(data, 8)

    def test_head_sharding(self):
        self.assertEqual(verify.draft_bytes(8, 154880) - verify.draft_bytes(8, 65536),
                         (154880 - 65536) * 6144 * 2 // 4)


if __name__ == "__main__":
    unittest.main()
