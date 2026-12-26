"""Verify the isolation of training rotations and complete reply scores."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from spec_interval import SLIDING
from spec_reader_sites import choose, compare, read, score


class ReaderSitesTest(unittest.TestCase):
    def report(self, name, direction, change):
        header = f"ReaderRun {name} {'a'*64} {direction} 4 1 2 3"
        rows = [f"ReaderSite {g} {m} {count} {change} {change} {change} {change}"
                for g, count in ((0, 4), (2, 8)) for m in SLIDING]
        totals = [f"ReaderCost AtSelect Drain {i} {change*56/12e6:+.5f} 0 0" for i in range(1, 5)]
        return [header, *rows, *totals]

    def test_cell_coverage_and_totals(self):
        lines = self.report("forward", 1, -3000)
        _, _, counts, data = read(lines, 1)
        self.assertEqual(counts, {4: 4, 2: 8})
        self.assertEqual(score(data, data.keys(), counts), [-.014]*4)
        self.assertEqual(score(data, {(8, 4)}, counts), [-.00025]*4)
        for bad in (lines[:1]+lines[2:], lines+lines[1:2], lines[:-1],
                    [s.replace("-0.01400", "-0.01200") for s in lines]):
            with self.assertRaises(ValueError):
                read(bad, 1)
        with self.assertRaises(ValueError):
            read(lines, -1)

    def test_both_rotations_must_win(self):
        a = {(8, 2): [-3, 1], (13, 2): [-9, -3], (18, 3): [0, 0]}
        b = {(8, 2): [-1, -2], (13, 2): [1, 0], (18, 3): [-1, -1]}
        self.assertEqual(choose(a, b), {(8, 2)})
        with self.assertRaises(ValueError):
            choose(a, {})

    def test_score_retains_holdout_losses(self):
        with TemporaryDirectory() as root:
            files = []
            for label, sign, change in (("a", 1, -3000), ("b", -1, -6000), ("c", 0, 3000)):
                path = Path(root)/label
                path.write_text("\n".join(self.report(label, sign, change)))
                files.append(path)
            with redirect_stdout(StringIO()) as out:
                compare(*files[:2], files[2:])
                self.assertIn("c Selected +0.01400", out.getvalue())
                with self.assertRaisesRegex(ValueError, "reused"):
                    compare(*files[:2], files[2:]*2)
