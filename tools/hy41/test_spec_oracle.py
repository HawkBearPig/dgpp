"""Controls for the recorded expert pair experiment."""

import unittest

from spec_oracle import (direct_checks, direct_plan, history, live_release, milestones, overlap,
                         plan, seed_nodes, verify)


class OracleTest(unittest.TestCase):
    def setUp(self):
        self.lines = [f"ISSUE_ORACLE 0 0 8 {a} 0 1 2 {int(a!=0)} {max(0, a-1)} 0 0 3538944"
                      for a in range(4)]
        self.entries = [((2,), None, {0: 8, 1: 13}, ((), tuple(range(7, 23))))]
        self.steps = {i: ((0, max(0, i-2), 0, 0), []) for i in range(6)}
        self.records = [f"ISSUE_ORACLE_STEP 0 0 {i} {4 if i<2 else i-2} 2 16 7 8"
                        for i in self.steps]

    def test_dependencies_and_size(self):
        self.assertEqual(plan(self.lines, 0, {0: 2}, [8]), {8: 1})
        for replacement in ("1 2 1 1 3538944", "0 2 0 0 3538944", "1 1 0 0 3538944",
                            "1 2 0 0 1769472"):
            with self.assertRaises(ValueError):
                plan(self.lines[:-1]+[self.lines[-1].replace("1 2 0 0 3538944", replacement)], 0, {0: 2}, [8])
        with self.assertRaises(ValueError):
            plan([self.lines[0].replace("0 0 3538944", "1 1 3538944")]+self.lines[1:], 0, {0: 2}, [8])

    def test_pair_is_in_exact_table_order_at_each_position(self):
        def check(rows, audit):
            verify(self.lines+rows, 0, self.steps, self.entries, [8], audit)
        check(self.records, True)
        check(self.records[:2], False)
        for bad in (self.records[:-1], self.records+self.records[:1],
                    self.records[:-1]+[self.records[-1].replace("16 7 8", "16 8 7")],
                    [self.records[0].replace("16 7 8", "17 7 8")]+self.records[1:]):
            with self.assertRaises(ValueError):
                check(bad, True)
        with self.assertRaises(ValueError):
            check(self.records, False)
        self.entries[0][2][1] = 14
        with self.assertRaises(ValueError):
            check(self.records, True)

    def test_sharing_placement_and_control(self):
        lines = [f"ISSUE_ORACLE 0 0 8 {a} 0 1 2 {int(a!=0)} {p} {int(a==0)} {int(a==0)} 3538944"
                 for a, p in enumerate((0, 3, 1, 4))]
        verify(lines+self.records, 0, self.steps, self.entries, [8], True, sharing=True)
        for old, new in (("0 0 1 1 3538944", "0 0 0 0 3538944"),
                         ("1 3 0 0", "1 4 0 0"), ("1 4 0 0", "1 4 1 1")):
            with self.assertRaises(ValueError):
                plan([s.replace(old, new) for s in lines], 0, {0: 2}, [8], sharing=True)
        with self.assertRaises(ValueError):
            plan(lines, 0, {0: 2}, [8])

    def test_live_selection_reader(self):
        lines = [f"ISSUE_DIRECT 0 0 8 {a} 0 1 2 {min(a,2)} {int(a==3)} 1 1 3538944 24 0 4"
                 for a in range(4)]
        layers = direct_plan(lines, 0, {0: 2}, [8])
        for old, new in (("2 1 1 1 3538944", "2 0 1 1 3538944"),
                         ("2 1 1 1 3538944", "1 1 1 1 3538944"), ("24 0 4", "20 0 4")):
            with self.assertRaises(ValueError):
                direct_plan(lines[:-1]+[lines[-1].replace(old, new)], 0, {0: 2}, [8])
        checks = [f"ISSUE_DIRECT_CHECK 0 {a+2} {a} 16" for a in (1, 2, 3)]
        def check(rows, audit):
            direct_checks(rows, 0, self.steps, self.entries, [8], layers, audit)
        check(checks, True)
        check([], False)
        for bad in (checks[1:], checks+checks[:1], [checks[0].replace("16", "15")]+checks[1:]):
            with self.assertRaises(ValueError):
                check(bad, True)
        with self.assertRaises(ValueError):
            check(checks, False)

    def test_sharing_measures_intersections_and_signed_gaps(self):
        times = [(0, 1000), (1000, 2000), (2000, 5000), (4000, 9000), (9000, 13000),
                 (9500, 16500), (15000, 20000), (23000, 24000), (5000, 11000), (10200, 11000)]
        pairs = {"Output": ([], 0, 1), "Input": ([], 2, 3)}
        expert = (4, None, 9, 5, 6, None, None, 7)
        self.assertEqual(milestones(times, pairs, expert, 1, sharing=True)[-4], 0.5)
        self.assertEqual(milestones(times, pairs, expert, 3, sharing=True)[-4], -3.5)
        self.assertEqual(milestones(times, pairs, expert, 3, select=3)[-4], 0.5)
        self.assertEqual(milestones(times, pairs, expert, 2, select=3)[-4], -1.5)
        self.assertEqual(live_release(times, pairs, (8, 3, 9, 5, 6), expert),
                         (4, 4, 5.2, 6, 4.5, 11.5, 4, 8, 100))
        costs = overlap(times, pairs, (8, None, 9, 5, 6), expert)
        self.assertEqual(costs, (0, 1.5, 3.5, 1.5, 7, 5, 6, 4, 0, 4, 2, 5, 3, 18))
        times[4] = 8500, 13000
        costs = overlap(times, pairs, (8, None, 9, 5, 6), expert)
        self.assertEqual(costs[8], -0.5)
        self.assertEqual(sum(costs[7:-1]), costs[-1])

    def test_recorders_only_on_seed(self):
        nodes = ["ISSUE_ORACLE_NODE 2 1 13 4 235", "ISSUE_ORACLE_NODE 2 1 18 4 245"]
        self.assertEqual(seed_nodes(nodes, 2, [1], [13, 18]), {1: {235, 245}})
        for bad in (nodes[:1], nodes+nodes, [nodes[0], nodes[1].replace("245", "235")],
                    [nodes[0], nodes[1].replace("4 245", "1 245")]):
            with self.assertRaises(ValueError):
                seed_nodes(bad, 2, [1], [13, 18])

    def test_first_load_and_end_of_reader_are_distinct(self):
        times = [(0, 1000), (1000, 5000), (5300, 6000), (7000, 10000),
                 (10000, 12000), (5200, 12300), (12000, 20000), (23000, 23400)]
        pairs = {"Output": ([], 0, 1), "Input": ([], 2, None)}
        expert = (4, None, 3, 5, 6, None, None, 7)
        sample = milestones(times, pairs, expert, 3)
        self.assertEqual(sample, (4, 5, 9, 4.2, 11.3, 11, 11, 19, 22, 0.2, 6.8, -0.3, 0))
        times[5] = 6050, 11800
        self.assertEqual(milestones(times, pairs, expert, 2)[-4:], (0.05, 5.95, 0.2, 100))

    def test_history_never_sees_current_ids_or_double_counts_ranks(self):
        entries = [((3,), None, {1: 13}, {1: ids})
                   for ids in [(2, 3, 4), (1, 3, 4), (2, 5, 3, 4)]]
        self.assertEqual(list(history(entries, [8], 2)), [
            ("Previous", 3, 1, 1), ("Frequent", 3, 1, 1),
            ("Previous", 3, 0, 1), ("Frequent", 3, 0, 2)])
        with self.assertRaises(ValueError):
            list(history(entries, [8], 0))
