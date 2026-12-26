"""Synthetic calendar metadata, paired GPU clocks and counter boundaries."""

import unittest

from spec_calendar import (ARMS, MIB, burst_misses, check_markers, clock_markers,
                           interior)
from spec_report import parse
from test_spec_report import layout, step


def records(g=1, rows=1, prefix=MIB, control=False):
    moved = 175 * prefix
    readers = (465, 466, 384, 384)[rows-1]
    chain, custom = (300, 41) if rows >= 3 else (382, 0)
    current = "176 0 0" if control else f"0 0 {moved}"
    return [f"SPEC_CALENDAR_LAYOUT 0 {g} {chain} {custom} 41 37 {prefix} {int(control)}",
            f"SPEC_CALENDAR_ARM 0 {g} 1 {current}",
            f"SPEC_CALENDAR_ARM 0 {g} 2 176 {moved} 0",
            f"SPEC_CALENDAR_ARM 0 {g} 3 176 {moved} {moved}",
            f"SPEC_CALENDAR 0 {g} 1 {rows} {readers} 1200000000 176 {moved} {4*MIB}"]


class CalendarTest(unittest.TestCase):
    def test_graph_markers_including_one_row(self):
        header = "SPEC_SHAPE 0 1 1 1 " + " ".join(map(str, layout(1, 1)))
        lines = records()
        graphs, _ = parse([header, *lines, step(end=63, arm=3)], 0)
        plan = check_markers(lines, 0, graphs)
        self.assertEqual((plan.control, plan.reserve, plan.moved), (False, 4*MIB, 175*MIB))
        graphs[2] = (1, 3, layout(1, 3))
        graphs[3] = (4, 4, layout(4, 4))
        control = records(control=True) + records(2, 3, control=True)
        self.assertTrue(check_markers(control, 0, graphs).control)
        for bad in (lines, control + records(3, 4), lines + records(2, 3, control=True),
                    lines + records(2, 3, prefix=65536)):
            with self.assertRaises(ValueError):
                check_markers(bad, 0, graphs)

    def test_reject_partial_policy_or_wrong_volume(self):
        lines = records()
        graphs = {1: (1, 1, layout(1, 1))}
        for bad in (lines[1:], lines[:-1], lines + [lines[1]], lines[:2] + lines[3:],
                    records(prefix=0), records(prefix=2048), records(prefix=2*MIB),
                    [lines[0].replace("41 37", "41 36")] + lines[1:],
                    lines[:-1] + [lines[-1].replace("465", "466")],
                    lines[:3] + [lines[3].rsplit(" ", 1)[0] + " 0"] + lines[4:],
                    [lines[0], records(control=True)[1], *lines[2:]]):
            with self.assertRaises(ValueError):
                check_markers(bad, 0, graphs)
        with self.assertRaises(ValueError):
            check_markers(lines, 1, graphs)

    def test_requested_limit_and_device_rounding(self):
        graphs = {1: (1, 1, layout(1, 1))}

        def rounded(actual):
            lines = records()
            lines[-1] = lines[-1].rsplit(" ", 1)[0] + f" {actual}"
            return [f"SPEC_L2_LIMIT 0 1 {4*MIB} {actual}", *lines]

        plan = check_markers(rounded(4*MIB+65536), 0, graphs)
        self.assertEqual((plan.requested, plan.reserve), (4*MIB, 4*MIB+65536))
        for bad in (rounded(0), rounded(MIB-1), rounded(18*MIB+1),
                    rounded(2*MIB)[:1] + rounded(3*MIB)[1:]):
            with self.assertRaises(ValueError):
                check_markers(bad, 0, graphs)

    def test_interior_disjoint_accounting_on_local_clocks(self):
        # A short synthetic reply has exactly one interior start-to-start interval.
        shape = (1, 4, layout(1, 4))
        ranks = []
        for r in range(4):
            rank = {}
            t = r * 10**15
            for i in range(4 * len(ARMS)):
                arm = ARMS[i//4]
                rank[i] = ((1, arm, 9, 10), range(t, t+480))
                t += 1000 + r*2 + arm
            ranks.append(rank)
        groups = list(interior([(shape, 9, 10)]*4, ranks))
        self.assertEqual(len(groups), 4)
        for rows, sweep, group in groups:
            self.assertEqual((rows, set(group)), (4, set(range(4))))
            for arm, data in group.items():
                self.assertEqual(data["Step"], (1003+arm)/1e6)
                self.assertEqual(data["Between"], (524+arm)/1e6)
                self.assertEqual(data["DFly"], 45/1e6)
                self.assertEqual(data["Experts"], 41/1e6)
                self.assertAlmostEqual(sum(data.values()), 2*data["Step"])
        ranks[0][9] = ((), range(479))
        with self.assertRaises(ValueError):
            list(interior([(shape, 9, 10)]*4, ranks))

    def test_pulses_bracket_whole_schedule(self):
        lines = [f"{kind} 1 1 {43*b+edge} 0 1" for b in range(len(ARMS))
                 for kind, edge in (("CALIBRATE", 0), ("PULSES", 0), ("PULSES", 42))]
        self.assertEqual(len(clock_markers(lines, 1, 43)["PULSES"]), 36)
        for bad in (lines[1:], lines[:-1], lines + lines[:1],
                    [lines[0].replace("1 1", "1 2"), *lines[1:]]):
            with self.assertRaises(ValueError):
                clock_markers(bad, 1, 43)

    def test_read_misses_exclude_prefill_and_last_gap(self):
        class Trace:
            times = range(0, 500001, 10000)

            def at(self, t):
                return t*t

        rank = {j+10: ((), [100000 + 20000*j, 115000 + 20000*j]) for j in range(6)}
        full, interior_mean, minus, plus = burst_misses(Trace(), lambda t: t+5, rank, 10, 6)
        self.assertEqual(full, (215005**2 - 100005**2)/6)
        for sample, delta in zip((interior_mean, minus, plus), (0, -5000, 5000)):
            self.assertEqual(sample, ((180005+delta)**2 - (120005+delta)**2)/3)
        trace = Trace()
        trace.times = [0, 100000, 200000, 300000]
        with self.assertRaises(ValueError):
            burst_misses(trace, lambda t: t, rank, 10, 6)


if __name__ == "__main__":
    unittest.main()
