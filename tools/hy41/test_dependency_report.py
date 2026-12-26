import unittest
from unittest.mock import patch

import dependency_report as report
from dependency_report import LocalClock, Sample, entry_intervals


class TraceTest(unittest.TestCase):
    def test_clock(self):
        c = LocalClock([(10, -2, 2), (20, -1, 5), (40, 0, 8)])
        self.assertEqual(c.convert(15), 16)
        self.assertEqual(c.convert(30), 33)
        with self.assertRaises(ValueError):
            c.convert(8)
        for bounds in [(10, 0, 10), (20, 5, 4), (30, 0, 3000)]:
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                LocalClock([(10, 0, 2), bounds, (40, 0, 2)])

    def test_offsets_cancel(self):
        # Three incoming and three outgoing edges per rank. All links
        # take ten ticks. The senders differ in both origin and post time.
        samples = []
        for i, offset in enumerate([0, 500, -200, 2000]):
            s = Sample(offset, offset + 2, offset + 22, offset + 3,
                       [offset + i + 5] * 3,
                       [offset + j + 15 for j in range(4) if j != i])
            samples.append(s)
            self.assertEqual(sum(s.intervals()), 22)
        self.assertAlmostEqual(sum(s.intervals()[3] for s in samples) / 4, 10)
        self.assertEqual(entry_intervals(samples[0], samples[1]), (478, 22, 500))
        with self.assertRaises(ValueError):
            entry_intervals(samples[1], samples[0])

    def test_parser(self):
        text = """DEP_CLOCK 1 10 0 0
DEP_CLOCK 1 20 0 0
DEP_CLOCK 1 100 0 0
DEP_ROW 1 1 27 0 1 1600 22 24 45 26 27 28 29 30 31 32 34 35 36 37 39 41
DEP_ROW 1 1 28 1 0 1536 49 54 84 57 58 59 60 61 62 63 68 0 73 0 81 0
DEP_ROW 1 1 29 2 2 24576 85 86 99 87 88 89 90 91 92 93 97 0 0 0 0 0
DEP_END 1 3"""
        with patch.object(report, "STEPS", {1: 1}), patch.object(report, "MESSAGES", 3):
            _, records, _ = report.parse(text, 1)
            self.assertEqual(records[1].posts, [59, 61, 63])
            self.assertEqual(records[1].arrivals, [68, 73, 81])
            self.assertEqual(records[2].intervals(), (1, 1, 6, 4, 0, 2))
            for before, after in [("DEP_END 1 3", ""), ("37 39 41", "0 39 41"),
                                  ("68 0 73", "68 0 85"), ("28 1 0", "30 1 0"),
                                  ("85 86 99", "83 86 99"), ("27 28 29", "27 28 0")]:
                with self.subTest(before=before), self.assertRaises(ValueError):
                    report.parse(text.replace(before, after), 1)
