from collections import Counter
import unittest

from spec_regions import partition, plan, regions, replay_partition
from spec_report import intervals
from test_spec_report import layout


class Integral:
    @staticmethod
    def at(t):
        return t * 3


class WholeRegions(unittest.TestCase):
    def setUp(self):
        self.shape = (1, 3, layout(1, 3))
        self.names = intervals(*self.shape)
        self.groups = list(regions(self.names))

    def test_complete_matrices(self):
        counts = Counter(key for key, _, _ in self.groups)
        self.assertEqual(counts["Experts"], 41)
        self.assertEqual(counts["Five sliding"] + counts["Five indexed"], 37)
        self.assertEqual(counts["Seven exchanges"], 3)
        self.assertEqual([v for _, a, b in self.groups for v in range(a, b)], list(range(479)))
        fixed = list(range(240))
        positions = [j for j, key in enumerate(self.names[::2]) if key == "Experts"]
        entry = ((3, sum(fixed), 0), fixed, positions, [[1]]*41)
        schedule, totals = plan([(self.shape, 100, 101)], [entry])
        self.assertEqual(schedule, [self.groups])
        self.assertEqual(sum(totals.values()), sum(fixed) + 41*2654208)
        self.assertEqual(totals["Corrections"], sum(fixed[234:]))
        positions[0] -= 1
        with self.assertRaises(ValueError):
            plan([(self.shape, 100, 101)], [entry])

    def test_shift_preserves_edges_and_gaps(self):
        rows = {i: [5000000*i + 10000*j for j in range(480)] for i in range(8)}
        schedule = [self.groups]*4
        plain, pm, volume, left, right = partition(schedule, rows, Integral(), lambda t: t+1000)
        self.assertEqual(plain, pm)
        self.assertEqual(plain["Gaps"], 3*210000)
        self.assertEqual(sum(plain.values()), rows[3][-1]-rows[0][0])
        self.assertEqual(sum(volume.values()), 3*sum(plain.values()))
        self.assertEqual(sum(left.values()), sum(right.values()))
        self.assertEqual(right["Opening"]-left["Opening"], 30000)
        rows[1][0] = rows[0][-1]-1
        with self.assertRaises(ValueError):
            partition(schedule, rows, Integral(), lambda t: t)

    def test_reject_missing_clock_and_wrong_draft(self):
        rows = {i: [5000000*i + 10000*j for j in range(480)] for i in range(8)}
        with self.assertRaises(ValueError):
            partition([self.groups[:2]+self.groups[3:]]*4, rows, Integral(), lambda t: t)
        self.names[433] = "Head"
        with self.assertRaises(ValueError):
            list(regions(self.names))

    def test_replayed_ranges_keep_the_live_region_names(self):
        cuts = [(j*20+4, j*20+13) for j in range(41)]
        result = replay_partition(self.groups, cuts, 900)
        self.assertEqual(sum(result.values()), 900)
        self.assertEqual(result["Experts"], 41*9)
        self.assertEqual(result["Opening"], 4)
        self.assertEqual(result["Tail"], 87)
        self.assertEqual(result["Seven exchanges"], 33)
        self.assertEqual(result["Five sliding"] + result["Five indexed"], 37*11)
        for bad in (cuts[:-1], [cuts[1]] + cuts[1:], cuts[:-1]+[(805, 901)]):
            with self.assertRaises(ValueError):
                replay_partition(self.groups, bad, 900)
