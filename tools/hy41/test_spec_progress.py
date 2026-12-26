from types import SimpleNamespace
import unittest

from spec_progress import Progress, exposure, paired, parse, windows


class ProgressTest(unittest.TestCase):
    line = "PROGRESS 0 1 7 7 4 100 0 10 5 120 50 20 2 150 125 11 5 170 175 9 2"
    steps = {0: None, 1: (None, [90, 104, 169, 180])}

    def test_only_complete_periods_and_duration_weighted_clock(self):
        s = parse(["unrelated", self.line], 0, self.steps)[1]
        self.assertEqual(s.inside(100, 150), Progress(2500, 15, 3.5, 25))
        self.assertEqual(s.inside(101, 169), Progress(2500, 20, 2, 30))
        self.assertIsNone(s.inside(101, 149))

    def test_identity_stop_clock_and_coverage(self):
        for lines in ([], [self.line] * 2,
                      [self.line.replace("0 1 7", "1 1 7")],
                      [self.line.replace("7 7", "7 8")],
                      [self.line.replace("7 4", "7 3")],
                      [self.line.replace("100 0", "105 0")],
                      [self.line.replace("170 175", "168 175")],
                      [self.line.replace("120 50", "120 0")],
                      [self.line.replace("20 2", "30 2")]):
            with self.subTest(lines=lines), self.assertRaises(ValueError):
                parse(lines, 0, self.steps)

    marks = ["0 7 I 0 100 0", "0 9 I 2 102 0",
             "1 7 M 110 210 1000", "1 9 M 105 205 700",
             "2 7 C 212 312 10000", "2 9 C 220 320 8000"]
    clock = SimpleNamespace(convert=lambda t: 2000+t)

    def test_common_window_with_guard_and_inclusive_endpoints(self):
        spans = windows(self.marks, self.clock, 5)
        self.assertEqual(spans[1], (2115, 2200, "M", 17))
        self.assertEqual(exposure(spans, 2115, 2200), "M")
        self.assertIsNone(exposure(spans, 2114, 2200))
        self.assertIsNone(exposure(spans, 2115, 2201))
        self.assertIsNone(exposure(spans, 2020, 2270))

    def test_partial_or_inconsistent_workers(self):
        for lines in ([], self.marks[:-1], self.marks[2:], self.marks + self.marks[:1],
                      self.marks[:-1] + ["2 9 M 220 320 8000"],
                      self.marks[:-1] + ["2 9 C 209 320 8000"],
                      self.marks[:-1] + ["2 9 C 311 320 8000"]):
            with self.subTest(lines=lines), self.assertRaises(ValueError):
                windows(lines, self.clock, 5)

    def test_match_conditions_at_one_position_only(self):
        runs = [{1: ("M", 3), 2: ("I", 1), 3: ("I", 1)},
                {1: ("I", 1), 2: ("I", 2), 3: ("C", 2)},
                {1: ("C", 2), 2: ("M", 3)}]
        self.assertEqual(list(paired(runs)), [(1, (1, 2, 3))])
        with self.assertRaises(ValueError):
            list(paired(runs[:2]))
