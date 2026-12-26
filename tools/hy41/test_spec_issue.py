"""Checks for the Hy4.1 reader and exchange experiments."""

import unittest

from spec_delivery import EXPERIMENTS, direction, regroup, step_arm, validate
from spec_fold import (ADMISSION, BALANCE, COMPACT, DIRECT, DRAIN, EXPERIMENTS as FOLD_MODES,
                       INDEXED, INDEXED_SITES, ORACLE_INPUT, ORACLES, PAIR_STUDIES, PARALLEL_STUDIES, PROJECTION_STUDIES,
                       ROUTER_STUDIES, SHARING, SUPPLEMENT)
from spec_staged import ARMS
from spec_interval import ISSUE_GROUPS, ISSUE_QUERY, SLIDING, issue_mode
from spec_issue import STAGES, clock_fit, leads, spans
from spec_issue_bands import bands
from spec_issue_trace import (IndexedPath, additions, indexed_gather_times, indexed_grid_times,
                              opening_times, residual_times)
from kernel_report import records


class IssueTest(unittest.TestCase):
    def test_indexed_gather_overlap_and_down_origin(self):
        path = IndexedPath(*range(17))
        times = [(1000*i+700, 1000*i+1700) for i in path]
        times[13] = (12700, 16700)
        times[9] = (10700, 13700)
        times[12] = (12700, 18700)
        times[14] = (15700, 18700)
        self.assertEqual(indexed_grid_times(times, path)[-5:], (0, 0, 0, 100, 0))
        self.assertEqual(indexed_gather_times(times, path),
                         (11, 12, 16, 16, 15, 18, 16, 17, 4, 1, 4, 1, 0))
        times[9] = (10700, 11700)
        self.assertEqual(indexed_gather_times(times, path)[-4:], (0, 4, 1, 100))

    def test_openings_measure_actual_grid_starts(self):
        times = {0: (1000, 9000), 1: (9200, 11000), 2: (7000, 14000),
                 3: (16500, 25000), 4: (25500, 31000), 5: (8100, 17000)}
        self.assertEqual(opening_times(times, (0, 1, 2, 3, 4, 5)),
                         (2, -2, 16, 22, 100, -.9, 100, 100))
        times[2] = (12000, 19000)
        times[5] = (26000, 30000)
        self.assertEqual(opening_times(times, (0, 1, 2, 3, 4, 5)),
                         (2, 3, 16, 22, 0, 17, 0, 0))
        self.assertEqual(opening_times(times, (0, 1, 2, 3, 4)), (2, 3, 16, 22, 0))

    def test_feasible_offset_is_an_intersection(self):
        bus = {i: i+300 for i in range(239)}
        ts = [i*10000 for i in range(480)]
        times = {node: (ts[2*i+1]+500, ts[2*i+2]+3500) for i, node in bus.items()}
        times[300] = (ts[1]+1100, ts[2]+2500)
        times[538] = (ts[477]+800, ts[478]+2100)
        self.assertEqual(clock_fit(bus, times, ts), (1600, 1000))
        times[535] = (ts[471]+2200, ts[472]+2400)
        with self.assertRaises(ValueError):
            clock_fit(bus, times, ts)

    def test_span_and_band_accounting(self):
        ts = [i*i*100 for i in range(480)]
        m = 100
        nodes = dict(Norm=10, Query=20, Value=30)
        shift = 475
        times = {k: (0, ts[206]+k+shift) for k in nodes.values()}
        t = spans(ts, m, times, nodes, shift)
        self.assertEqual(len(t), len(STAGES)+1)
        self.assertEqual(t[6:9], [ts[206]+k for k in nodes.values()])
        self.assertEqual(bands(ts, m), (t[4]-t[0], t[9]-t[4], t[12]-t[9]))
        times[10] = (0, ts[207]+shift+1)
        with self.assertRaises(ValueError):
            spans(ts, m, times, nodes, shift)

    def test_partial_reader_overlap(self):
        events = {0: (1000, 4000), 1: (3500, 12000), 2: (3000, 5000), 3: (4500, 11000)}
        self.assertEqual(leads(events, [0, 1], 2, 3), (11, 3.5, -7, -7.5, -1, 0, 0, 100))
        self.assertEqual(leads(events, [0], 2, 3)[5:], (100, 0, 0))

    def test_readers(self):
        for mode, expected in enumerate((ISSUE_QUERY, ISSUE_GROUPS, *EXPERIMENTS, *FOLD_MODES)):
            lines = []
            for g, width in enumerate((3, 4, 2, 1)):
                lines.extend([f"SPEC_SHAPE 3 {g} 1 {width}", f"SPEC_EARLY_DOWN 3 {g} 41"])
                attn, ffn = (14, 7) if width == 1 else (21, 4)
                arms = range(4) if expected in PARALLEL_STUDIES else (1, 2, 3)
                lines.extend(f"ISSUE_PLAN 3 {g} {m} {arm} {mode} 16121856 {attn<<20} {ffn<<20}"
                             for arm in arms for m in SLIDING)
                if expected == DRAIN:
                    lines.extend(f"ISSUE_DRAIN 3 {g} {m} {arm} {int(arm >= 2)} {int(arm == 3)}"
                                 for arm in arms for m in SLIDING)
                if expected == INDEXED:
                    lines.append(f"ISSUE_INDEXED_WORDS 3 {g} 171504")
                    for arm, edge in enumerate(("1 1", "0 0", "0 0", "1 2")):
                        for m in INDEXED_SITES:
                            lines.append(f"ISSUE_INDEXED 3 {g} {m} {arm} {width} 1769472 1769472 "
                                         f"1179648 663552 147456 9437184 {int(arm > 0)} {int(arm >= 2)} "
                                         f"{edge} {edge} {1+int(arm > 0)}")
                if expected in PROJECTION_STUDIES:
                    for arm in arms:
                        for m in SLIDING:
                            lines.append(f"ISSUE_DRAIN 3 {g} {m} {arm} 1 1")
                            if expected == BALANCE:
                                n = 1769472 if arm >= 2 and width > 1 else 0
                                lines.append(f"ISSUE_BALANCE 3 {g} {m} {arm} {width} {n}")
                            if expected == SUPPLEMENT:
                                port = arm-1 if arm >= 2 and width > 1 else 0
                                lines.append(f"ISSUE_AUX 3 {g} {m} {arm} {width} {port} "
                                             f"{1769472 if port else 0}")
                            if expected in ORACLES:
                                i = SLIDING.index(m)
                                parent = (0, 3, 1, 4)[arm] if expected == SHARING else max(0, arm-1)
                                edge = int(parent == 0)
                                lines.append(f"ISSUE_ORACLE 3 {g} {m} {arm} {i} {i+1} {width} "
                                             f"{int(arm>0)} {parent} {edge} {edge} 3538944")
                            if expected == DIRECT:
                                i = SLIDING.index(m)
                                lines.append(f"ISSUE_DIRECT 3 {g} {m} {arm} {i} {i+1} {width} "
                                             f"{min(arm, 2)} {int(arm == 3)} 1 1 3538944 32 0 4")
                            for side in range(2):
                                selected = bool(arm & (1 << side))
                                new = int(selected) * (2 + side if expected == COMPACT else 1)
                                if expected == BALANCE:
                                    new = 3 if side and arm & 1 else 0
                                if expected == SUPPLEMENT:
                                    new = 3 if side and arm else 0
                                if expected in (*PAIR_STUDIES, INDEXED):
                                    new = 3 if side and expected == ORACLE_INPUT else 0
                                dims = ("50 96", "72 192") if new else ("13 128", "48 96")
                                lines.append(f"ISSUE_RELAY 3 {g} {m} {arm} {side} {int(new)} "
                                             f"1 1 {dims[side]} 128 0 2")
                if expected in ROUTER_STUDIES:
                    for arm in arms:
                        changed = int(arm > 0 and width > 1)
                        early = int(changed and arm >= 2)
                        port = 2 if early and arm == 3 else 1
                        if port == 2 and expected == ADMISSION:
                            port = 0
                        lines.append(f"ISSUE_ROUTER_GRID 3 {g} {arm} {width} 128 0 2")
                        lines.extend(f"ISSUE_ROUTER 3 {g} {m} {arm} {changed} {early} {int(bool(port))} {port}"
                                     for m in SLIDING)
            self.assertEqual(issue_mode(lines, 3), expected)
            if expected == INDEXED:
                for corrupted in ("147456", "171504", "1 2 1 2 2"):
                    with self.assertRaises(ValueError):
                        issue_mode([s.replace(corrupted, "0") if s.startswith("ISSUE_INDEXED") else s
                                    for s in lines], 3)
            for bad in (lines[2:], lines[:-1], lines+[lines[-1]], lines[:-1]+[lines[-1]+"0"]):
                with self.assertRaises(ValueError):
                    issue_mode(bad, 3)

    def test_verified_deliveries(self):
        steps = {i: ((0, i, 45, 46), list(range(1010, 1200, 10))) for i in (0, 1)}
        good = "ISSUE_MATCH 3 1 1 37792 0 9 29 49 69 89"
        self.assertEqual(validate([good], 3, steps, {0: 2}, [0]),
                         {1: [1019, 1039, 1059, 1079, 1099]})
        residual = "ISSUE_MATCH 3 1 1 19968 0"
        self.assertEqual(validate([residual], 3, steps, {0: 2}, [0], True), {1: []})
        with self.assertRaises(ValueError):
            validate([residual+" 9"], 3, steps, {0: 2}, [0], True)
        for bad in ([], [good]*2, [good[:-3]], [good.replace(" 0 ", " 1 ")],
                    [good.replace("29", "9")], [good.replace("69", "71")],
                    [good.replace("37792", "18896")]):
            with self.assertRaises(ValueError):
                validate(bad, 3, steps, {0: 2}, [0])

    def test_timeline_variant_requires_every_seed_node(self):
        lines = ["KN 1 21 0 4 1 512 gather", "KT 21 3 100 105", "KT 22 3 105 109",
                 "KT 21 4 150 155", "KT_COUNT 3"]
        steps = {0: ((1, 0, 45, 46), []), 1: ((1, 3, 46, 47), [])}
        empty = additions([], 2, steps, 1, False)
        with self.assertRaises(ValueError):
            records(lines, steps, extra_nodes=empty)
        with self.assertRaises(ValueError):
            additions(["ISSUE_SEED 2 1 9 1 22"], 2, steps, 1, True)
        _, launches = records(lines, steps, extra_nodes={0: {22}, 1: set()})
        self.assertEqual(launches[1], {21: (150, 155)})

    def test_negative_residual_lead_is_early(self):
        ts = list(range(0, 140, 10))
        times = {1: (1038, 1039), 2: (1039, 1049)}
        self.assertEqual(residual_times(0, ts, times, 1000, {"Low": ([], 1, 2)}, 1),
                         (10, 8, -1, 100, -1, 9, 30, 90))

    def test_each_width_and_position_experiences_all_four_arms(self):
        n = 43
        for sign in (-1, 1):
            markers = [f"ISSUE_CROSS 2 {g} {sign}" for g in range(4)]
            self.assertEqual(direction(markers, 2), sign)
            with self.assertRaises(ValueError):
                direction(markers[1:], 2)
            steps = {b*n+k: (step_arm(b, k, sign), k)
                     for b in range(len(ARMS)) for k in range(n)}
            for b in range(2, len(ARMS)):
                for k in range(0, n-3, 4):
                    self.assertEqual(sorted(steps[b*n+k+j][0] for j in range(4)), list(range(4)))
            paired, = regroup([steps], n, sign)
            for i, (a, k) in paired.items():
                self.assertEqual((a, k), (ARMS[i//n], i % n))
