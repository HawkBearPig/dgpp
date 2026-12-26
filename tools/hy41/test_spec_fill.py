import unittest
from array import array
from collections import defaultdict
from types import SimpleNamespace

from spec_fill import BLOCKS, CHUNK, Reading, account, arm, parse
from spec_repeats import replacements, step_ns


STEPS = 40


class SpecFillTest(unittest.TestCase):
    def test_rotations_hold_each_position_fixed(self):
        n = len(BLOCKS)
        for steps in (STEPS, 43):
            for pos in range(steps):
                arms = [arm(b*steps + pos, steps) for b in range(1, 2*n+1)]
                self.assertEqual(arm(pos, steps), 0)
                self.assertEqual(sorted(arms[:n]), list(range(n)))
                self.assertEqual(arms[:n], arms[n:][::-1])

    def test_count_loads_only_and_require_all_workers(self):
        lines = ["FILL 2 40 0 0", "FILL 2 41 1 2 101 510 10 102 503 7",
                 "FILL 2 42 2 2 102 510 10 103 503 7"]
        steps = {i: (None, [100, 150, 490, 500]) for i in (40, 41, 42)}
        values = parse(lines, 2, steps)
        self.assertEqual(values[40], Reading(0, 0, 0))
        self.assertEqual(values[41], Reading(0, 2, 10))
        self.assertEqual(values[42], Reading(17*CHUNK, 3, 10))
        for broken in (lines[:2], lines + lines[:1], [lines[0].replace("40 0", "40 1"), *lines[1:]],
                       [*lines[:2], lines[-1][:-2]], [*lines[:2], lines[-1].replace("510", "499")],
                       [*lines[:2], lines[-1].replace("103", "502")],
                       [*lines[:2], lines[-1].replace("103", "99")]):
            with self.subTest(broken=broken), self.assertRaises(ValueError):
                parse(broken, 2, steps)

    def test_complete_steps_subtract_local_times_before_averaging(self):
        ranks = [{0: (None, array("Q", [i*1000, i*1000+50])),
                  1: (None, array("Q", [i*1000+100+2*i, i*1000+180]))} for i in range(4)]
        self.assertEqual(step_ns(ranks, 0), 103)

    def test_windows_distinguish_passive_and_active_odd_modes(self):
        steps = {i: (None, [10, 12, 20, 30]) for i in (41, 43)}
        idle = "WINDOWS 1 41 1 8" + " 11 31 0" * 8
        active = "WINDOWS 1 43 3 8" + " 11 31 4" * 8
        records = parse([idle, active], 1, steps, True)
        self.assertEqual(records[41].size, 0)
        self.assertEqual(records[43].size, 32 * CHUNK)
        for bad in ([idle.replace("31 0", "31 4"), active],
                    [idle, active.replace("31 4", "31 0")],
                    [idle, active.replace("3 8", "3 4")]):
            with self.assertRaises(ValueError):
                parse(bad, 1, steps, True)

    def test_same_position_replacement_includes_negative_differences(self):
        cases = {(2, 8): [(3, False), (4, False), (40, False), (2, True), (10, True)],
                 (2, 9): [(77, True), (19, True)], (3, 8): [(2, False), (6, True)]}
        self.assertEqual(replacements(cases), ([-2, 6, 4], 2))

    def test_stage_attribution_preserves_time_and_shifted_volume(self):
        cells = defaultdict(lambda: [0.] * 5)
        layout = [("A", 0, 1), ("B", 1, 3), ("A", 3, 4)]
        counters = SimpleNamespace(at=lambda t: t*t)
        stamps = [10000, 11000, 12000, 14000, 16000]
        account(cells, layout, [0, 2, 3, 6, 9], [0, 3, 5, 7, 10], stamps, counters)
        self.assertEqual(cells["A"][:2], [5, 6])
        self.assertEqual(cells["B"][:2], [4, 4])
        for j, shift in enumerate((0, -5000, 5000), 2):
            self.assertEqual(cells["A"][j] + cells["B"][j],
                             (16000+shift)**2 - (10000+shift)**2)
        with self.assertRaises(ValueError):
            account(cells, layout, [1, 2], [3, 4], stamps, counters)
