"""Offline checks for verification suffix analysis."""
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import glm_loop_predict as study


@unittest.skipIf(np is None, "requires numpy")
class PredictTest(unittest.TestCase):
    def test_address_scope(self):
        from contextlib import redirect_stdout
        from io import StringIO

        ids = np.tile(np.arange(8), (103, 4, 1))
        p = study.Pass(10, 2, np.ones(3), ids, np.ones_like(ids))
        ids[:, 2:] += 8  # rejected rows must not seed the next forecast
        q = study.Pass(12, 1, np.ones(3), np.tile(np.arange(8), (103, 4, 1)), np.ones_like(ids))
        q.ids[51:79] += 8  # second visit completely different
        with redirect_stdout(StringIO()):
            prev, loop, sorted_loop = study.addresses([p, q])
        self.assertEqual(prev[-1].tolist(), [75 * 8, 103 * 8, 103 * 8])
        self.assertEqual(loop[-1, 0], 28 * 8)
        np.testing.assert_array_equal(loop[-1], sorted_loop[-1])

    def test_unique_reads_are_per_visit(self):
        ids = np.array([[[1, 2], [2, 3], [1, 3]], [[2, 3], [1, 2], [3, 4]]])
        self.assertEqual(study.new_experts(ids).sum(-1).tolist(), [[2, 1, 0], [2, 1, 1]])

    def test_prefix_only(self):
        cost = np.array([2., 2., 2.])
        self.assertEqual(study.choose(np.array([.1, .1, .1]), cost, 10), 1)
        self.assertEqual(study.choose(np.array([.8, .6, .1]), cost, 10), 3)
        self.assertEqual(study.choose(np.ones(3), cost, 10), 4)

    def test_no_future_features(self):
        ids = np.tile(np.arange(8), (103, 4, 1))
        p = study.Pass(10, 1, np.ones(3), ids, np.ones_like(ids))
        x = study.features(p, study.new_experts(ids), 4)
        ids[4:, 2:] += 8
        p.weights[4:] *= 2
        p.accepted = 4
        np.testing.assert_array_equal(x, study.features(p, study.new_experts(ids), 4))

    def test_trace_boundary(self):
        header = study.HEADER.pack(2, 1, 103, 8, 12, *([1.] * 7))
        data = np.tile(np.arange(8, dtype="<i4"), (103, 2, 2, 1))
        data[:, 1].view("<f4").fill(.125)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "trace"
            path.write_bytes(header + data.tobytes())
            p, = study.read(path)
            self.assertEqual((p.pos, p.accepted, p.rows), (12, 1, 2))
            self.assertEqual(p.weights.min(), .125)
            with self.assertRaises(ValueError):
                list(study.read(path, end=path.stat().st_size - 1))


if __name__ == "__main__":
    unittest.main()
