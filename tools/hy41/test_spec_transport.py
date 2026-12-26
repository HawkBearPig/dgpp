import unittest
from itertools import combinations
from statistics import mean

from dependency_report import Sample
from spec_transport import check_window, pair_delays


class TransportTest(unittest.TestCase):
    def test_clock_offsets_and_peer_order(self):
        for rails in (1, 2):
            # Each sender starts at a different time. The two directions
            # have different delays. No two local clocks share an origin.
            def post(a, b, lane):
                return 100 * a + 5 * b + lane

            def delay(a, b, lane):
                return 10 * a + b + lane

            ranks = []
            for a, base in enumerate((0, 3_000, -700, 15_000)):
                peers = [(b, lane) for b in range(4) if a != b for lane in range(rails)]
                posts = [base + post(a, b, lane) for b, lane in peers]
                seen = [base + post(b, a, lane) + delay(b, a, lane) for b, lane in peers]
                ranks.append(Sample(base, base, base + 500, base, posts, seen))
            values = pair_delays(ranks)
            for (a, b), v in zip(combinations(range(4), 2), values, strict=True):
                self.assertEqual(v, mean(delay(x, y, r) for x, y in ((a, b), (b, a))
                                         for r in range(rails)))
            self.assertAlmostEqual(mean(values), mean(s.intervals()[3] for s in ranks))
            ranks[1].arrivals.pop()
            with self.assertRaises(ValueError):
                pair_delays(ranks)

    def test_join_requires_identical_size_direction_and_both_edges(self):
        keys = [(1, 121, 0, 1, 512, 6)]
        records = [Sample(4, 5, 8, 6, [], [])]
        ticks = [1, 4, 8, 9]
        check_window([-512], ticks, keys, records)
        for sizes, stamps in [([512], ticks), ([-511], ticks), ([-512], [1, 3, 8, 9]),
                              ([-512], [1, 4, 7, 9]), ([], ticks)]:
            with self.subTest(sizes=sizes, stamps=stamps), self.assertRaises(ValueError):
                check_window(sizes, stamps, keys, records)
