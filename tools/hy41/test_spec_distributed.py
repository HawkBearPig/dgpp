"""Cross-check the TP4 speculative step and GPU arrival reports."""

from contextlib import redirect_stdout
from collections import Counter
from io import StringIO
import unittest

from spec_distributed import Regions, arrivals, regroup, transitions
from spec_handoff_sass import controlled_wait, counts
from spec_regions import regions
from spec_report import intervals
from spec_route_windows import Fork, windows
from spec_staged import ARMS
from test_spec_regions import Integral
from test_spec_report import layout


class Distributed(unittest.TestCase):
    def setUp(self):
        shape = (1, 3, layout(1, 3))
        self.path = [None, [(shape, i, i+1) for i in range(4)]]
        fixed = list(range(240))
        positions = [j for j, key in enumerate(intervals(*shape)[::2]) if key == "Experts"]
        self.entries = [((3, sum(fixed), 0), fixed, positions, [[1]]*41)]*4
        self.names = ["a", "b", "c", "d"]

    @staticmethod
    def ranks():
        return [[((i, arm), [r*90000000 + (4*b+i)*5000000 + j*10000 for j in range(480)])
                 for b, arm in enumerate(ARMS) for i in range(4)] for r in range(4)]

    def test_counter_reconciliation(self):
        plain, sampled = self.ranks(), self.ranks()
        report = Regions(self.path, self.entries, plain, sampled)
        misses = {}
        for b in range(2, len(ARMS)):
            for rank in sampled:
                report.collect(b, Integral(), lambda t: t, rank, 4*b, 4)
            misses[b] = (19790000*3/4,)
        with redirect_stdout(StringIO()) as out:
            report.report(self.names, misses)
            self.assertEqual(out.getvalue().count(" Total 4.9475 4.9475 14.8425 "), 4)
            self.assertEqual(out.getvalue().count(" Between 3.7200 3.7200 11.1600 "), 4)
            self.assertEqual(out.getvalue().count(" Combined 0.8400 0.8400 2.5200 "), 4)
            self.assertIn("TransitionGroup a Five indexed 9 Input 0.1800 0.1800 0.5400", out.getvalue())
            self.assertIn("TransitionGroup a Seven exchanges 3 Extra 0.1200 0.1200 0.3600", out.getvalue())
            misses[2] = (0,)
            with self.assertRaisesRegex(ValueError, "lost counter traffic"):
                report.report(self.names, misses)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            report.collect(2, Integral(), lambda t: t, sampled[0], 8, 4)
        plain[0][8] = ((99, 0), plain[0][8][1])
        with self.assertRaisesRegex(ValueError, "cursor"):
            Regions(self.path, self.entries, plain, sampled).collect(
                2, Integral(), lambda t: t, sampled[0], 8, 4)

    def test_inter_expert_partition(self):
        shape = self.path[1][0][0]
        parts = list(regions(intervals(*shape)))
        spans = list(transitions(shape, parts))
        self.assertEqual([i for _, a, b in spans for i in range(a, b)], list(range(479)))
        lengths = Counter()
        for key, a, b in spans:
            lengths[key] += b-a
        sites = [a//2 for key, a, _ in spans if key == ("Five sliding", "Output")]
        self.assertEqual(len(sites), 28)
        Regions(self.path, self.entries, self.ranks(), self.ranks(), sliding_sites=sites)
        with self.assertRaisesRegex(ValueError, "profiled sliding"):
            Regions(self.path, self.entries, self.ranks(), self.ranks(), sliding_sites=sites[::-1])
        totals, stages = regroup(lengths)
        self.assertEqual(sum(totals.values()), 479)
        self.assertEqual(stages, dict(Output=120, Extra=12, Low=40, Attention=80,
                                      Reduction=40, Input=80))

    def test_separate_late_entry_from_early_exit(self):
        ranks = self.ranks()
        # Same 30 us duration lead in two messages. Only the first has
        # a late entry, even with unrelated origins for the four clocks.
        for i, j, late in ((8, 1, True), (11, 431, False)):
            for r in range(4):
                ticks = ranks[r][i][1]
                for k in range(j+2, len(ticks)):
                    ticks[k] += 30000
                if late and r == 2:
                    ticks[j] += 30000
                if late or r != 2:
                    ticks[j+1] += 30000
        with redirect_stdout(StringIO()) as out:
            arrivals(self.names, self.path, ranks, 4)
        arm = self.names[ARMS[2]]
        self.assertIn(f"Arrival {arm} All 2 1 0 0 1 0 30.00 30.00 0.00", out.getvalue())
        self.assertIn(f"Matched {arm} All 1 30.00 0.00187 0", out.getvalue())
        # Both events fall in one physical reply. Only one is proven
        # late. The exchange duration increases on three ranks in each.
        ordered = [s.split() for s in out.getvalue().splitlines()
                   if s.startswith("ArrivalOrder ") and s.split()[1].isdigit()]
        self.assertEqual(len(ordered), 16)
        self.assertEqual(ordered[0][1:6], ["2", "0", "0", "1", "0"])
        self.assertEqual(ordered[0][6:], ["4.80500", "2.17125", "0.00750"])
        self.assertTrue(all(v[-1] == "0.00000" for v in ordered[1:]))

    def test_compensating_change_in_next_window(self):
        ranks = self.ranks()
        for r in range(4):
            ticks = ranks[r][8][1]
            if r == 1:
                ticks[31] += 30000
            # Pay 30 us this time, recover 5 us in the next interval.
            ticks[32] += 30000
            for k in range(33, len(ticks)):
                ticks[k] += 25000
        with redirect_stdout(StringIO()) as out:
            arrivals(self.names, self.path, ranks, 4)
        arm = self.names[ARMS[2]]
        self.assertIn(f"Matched {arm} All 1 30.00 0.00187 1 0.00 30.00 -5.00", out.getvalue())

    def test_reader_instructions(self):
        branch = "/*0140*/ BRA.U !UP0, 0x160 ;\n/*0150*/ ACQBULK ;"
        self.assertTrue(controlled_wait(branch))
        self.assertFalse(controlled_wait(branch.replace("0x160", "0x170")))
        load = ["LDG.E.128"]
        dot = ["FFMA"]*384
        self.assertEqual(counts("Late", ["ACQBULK"] + load*60 + dot), (0, 60, 0, 384))
        early = load*12 + ["ACQBULK"] + load*48 + dot
        self.assertEqual(counts("Early", early), (12, 48, 0, 384))
        self.assertEqual(counts("Controlled", ["ACQBULK"] + early), (12, 48, 0, 384))
        with self.assertRaisesRegex(ValueError, "optional wait"):
            counts("Controlled", load + ["ACQBULK"] + early[1:])
        for bad in (early[1:], early[:-1], ["STG.E"] + early):
            with self.assertRaises(ValueError):
                counts("Early", bad)
        with self.assertRaisesRegex(ValueError, "all three vectors"):
            counts("Drain", ["ACQBULK"])

    def test_routing_windows(self):
        site = Fork("Five sliding", 0, 1, 2, 3, 4, 5)
        times = [(1, 10), (8, 15), (16, 20), (19, 25), (28, 34), (24, 30)]
        def result():
            return next(windows([site], times))[1]
        self.assertEqual(result(), (20, 15, 10, 5, 3, 2, 0))
        times[4] = (24, 29)
        self.assertEqual(result(), (20, 15, 10, 5, 0, 4, 0))
        times[5] = (19, 22)
        self.assertEqual(result(), (12, 7, 2, 0, 0, 0, 1))
        with self.assertRaisesRegex(ValueError, "overlapping windows"):
            list(windows([site, site], times))
