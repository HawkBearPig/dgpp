import unittest

from spec_skew import Difference, difference, events
from test_spec_report import layout


class SkewTest(unittest.TestCase):
    def test_preceding_work_explains_short_exchange(self):
        # Independent GPU clocks. Rank 1 takes 60 extra ticks before
        # entering and recovers exactly that much inside the exchange.
        times = [(100, 115, 190), (50000, 50075, 50090), (2, 17, 90), (900, 915, 994)]
        self.assertEqual(difference(times), Difference(1, 58, 60, 60, 0))
        times[1] = (50000, 50015, 50030)
        self.assertEqual(difference(times), Difference(1, 58, 0, 60, -60))

    def test_tie_and_bad_clock(self):
        times = [(10, 20, 30)] * 4
        self.assertEqual(difference(times).lead, 0)
        with self.assertRaises(ValueError):
            difference(times[:3])
        with self.assertRaises(ValueError):
            difference(times[:3] + [(2, 1, 3)])

    def test_only_unprofiled_interior_target_exchanges(self):
        path = [((1, 4, layout(1, 4)), i + 100, i + 101) for i in range(5)]
        ranks = [{i: (None, list(range(480))) for i in (6, 7)} for _ in range(4)]
        rows = list(events(path, ranks))
        self.assertEqual(len(rows), 2 * 216)
        self.assertEqual({q[2] for q in rows}, {101, 102})
        self.assertEqual({q[3] for q in rows}, set(range(216)))
        self.assertEqual(sum(q[1] == "AttnSum" for q in rows), 84)
