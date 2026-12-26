"""Small exact schedules for the speculative graph fluid model."""

from collections import Counter
from math import inf
from pathlib import Path
import unittest
from unittest.mock import patch

from spec_flow import MIB, load, simulate, sweep, timeline
from spec_report import intervals
from test_spec_report import layout


class FlowTest(unittest.TestCase):
    def setUp(self):
        self.step = timeline([10, 4], [0, 6], [100, 103, 110, 112],
                             ["Start", "InGather", "Experts"])

    def test_inventory_and_conservation(self):
        details = {key: Counter() for key in ("exposed", "blocked", "exhausted")}
        # C=2. First work takes 5 ns. Seven ns of exchange can supply 14
        # bytes, but only four are eligible and the store holds two. The
        # second work streams eight bytes in 4 ns.
        flow = simulate([self.step], 2, 2, 1, 1, details=details)
        self.assertEqual((flow.ns, flow.payload, flow.prefetched, flow.peak), (16, 20, 2, 2))
        self.assertEqual((flow.floor, flow.exposed, flow.blocked, flow.exhausted), (24, 8, 2, 10))
        self.assertEqual(details["exposed"], {"Start": 4, "Experts": 4})
        self.assertEqual(details["blocked"], {"InGather": 2})
        self.assertEqual(details["exhausted"], {"InGather": 10})

    def test_expert_release_and_oracle(self):
        late = simulate([self.step], 2, inf, 1, 1)
        oracle = simulate([self.step], 2, inf, 1, 1, oracle=True)
        self.assertEqual((late.ns, late.prefetched, late.exposed), (15, 4, 6))
        self.assertEqual((oracle.ns, oracle.prefetched, oracle.exposed), (14, 10, 4))
        # Staging later fixed bytes never pays off the preceding router.
        step = timeline([0, 0, 2], [0, 8, 0], [0, 10, 10, 10, 10, 10],
                        ["Start", "Gather", "Experts", "Sum", "Output"])
        self.assertEqual(simulate([step], 1, 10, 1, 1).ns, 18)
        self.assertEqual(simulate([step], 1, 10, 1, 1, oracle=True).ns, 10)

    def test_no_cross_step_prefetch_even_with_unlimited_oracle(self):
        a = timeline([1], [0], [0, 30], ["A"])
        b = timeline([0], [20], [100, 101], ["B"])
        for oracle in (False, True):
            flow = simulate([a, b], 1, inf, 1, 1, oracle=oracle)
            self.assertEqual((flow.ns, flow.exhausted, flow.prefetched), (50, 29, 0))

    def test_retiming_and_capacity(self):
        self.assertEqual(simulate([self.step], 2, 0, 1, 1).ns, 17)
        self.assertEqual(simulate([self.step], 2, 0, .8, .5).ns, 13.5)
        # No clock floors leaves the stream time alone, even for unknown routes.
        cells = sweep([self.step], 2.5, 0, 0)
        self.assertTrue(all(late.ns == early.ns == 8 for late, early in cells.values()))
        big = timeline([0, 20*MIB], [0, 4*MIB], [0, 1, 2*MIB, 2*MIB],
                       ["Start", "Exchange", "Experts"])
        cells = sweep([big], 12, .9, 1)
        self.assertGreater(cells[1][0].ns, cells[18][0].ns)
        self.assertGreater(cells[24][0].ns, cells[24][1].ns)
        self.assertEqual(cells[48], cells[inf])

    def test_bad_inputs(self):
        for args in ((0, 0, 1, 1), (1, -1, 1, 1), (1, 0, 1.1, 0), (1, 0, 1, -.1)):
            with self.assertRaises(ValueError):
                simulate([self.step], *args)
        for ticks in ([1, 2, 3], [1, 3, 2, 4], [2, 2, 2, 2]):
            with self.assertRaises(ValueError):
                timeline([0, 1], [1, 0], ticks, ["A", "B", "C"])

    def test_match_only_middle_burst_and_subtract_rank_local_clocks(self):
        shape = (1, 2, layout(1, 2))
        routed = [int(s == "Experts") for s in intervals(*shape)[::2]]
        signature = ({}, [(shape, 1, 2), (shape, 2, 4)])
        entry = ((2,),)
        stream = signature, [entry]*2, [(10, 20, 30, 40)]*2
        ranks = []
        for r in range(4):
            rank = {}
            for i in (2, 3):
                t = 10**17*r + 500*i
                rank[i] = (None, range(t, t+480))
            ranks.append(rank)
        with (patch("spec_flow.phases", return_value=[{}]),
              patch("spec_flow.spec_stream.load", return_value=stream),
              patch("spec_flow.spec_stream.amounts", return_value=([0]*240, routed)),
              patch("spec_flow.spec_counters.unprofiled", return_value=(signature, ranks)),
              patch("spec_flow.same_scalar_work", return_value=True) as same):
            steps, gap, flat = load(None, Path(), None)
            self.assertEqual((len(steps), gap, flat), (8, 10.5, 10))
            self.assertEqual(simulate(steps, 1, 0, 1, 1).ns, 8*479)
            same.return_value = False
            with self.assertRaises(ValueError):
                load(None, Path(), None)
            same.return_value = True
            routed[0] = 1
            with self.assertRaises(ValueError):
                load(None, Path(), None)


if __name__ == "__main__":
    unittest.main()
