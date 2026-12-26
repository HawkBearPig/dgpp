"""Check the timing and numerical coverage required by the live reduction experiments."""

from contextlib import redirect_stdout
from io import StringIO
import unittest

from spec_fold import (DRAIN, ENDPOINTS, EXTRA, FORK, OPENING, PUBLISH, ROUTER, SPLIT,
                       drain_times, extra_words, indexed_times, opening_sites, opening_times, reader_delta,
                       resources, row_clocks, times, with_gaps)
from spec_fold_sass import counts
from spec_fold_traffic import KEYS, integrate
from spec_interval import ARMS, WORDS, fold_bands, paired
from spec_issue_trace import (drain_grid_times, opening_grid_times, opening_leads, router_grid_times,
                              router_path, siblings, split_times)


class FoldTest(unittest.TestCase):
    def test_indexed_window_charges_both_experts_and_all_five_exchanges(self):
        ts = [j*j for j in range(60)]
        parts = indexed_times(ts, 23)
        self.assertEqual(sum(parts[:11]), ts[57]-ts[46])
        self.assertEqual(parts[-3:], tuple(ts[j]-ts[46] for j in (51, 53, 57)))
        self.assertEqual(opening_sites([ts], [23], indexed=True)[23],
                         (parts[-2]/1000, parts[-1]/1000))
        with self.assertRaises(ValueError):
            indexed_times(ts[:46]+[ts[47]]+ts[47:], 23)

    def test_down_read_charges_the_expert_exactly_once(self):
        ts = [i*i for i in range(42)]
        left, right = (drain_times(ts, m) for m in (8, 13))
        self.assertEqual(left[-3:], (ts[21]-ts[16], ts[23]-ts[16], ts[26]-ts[16]))
        self.assertEqual(sum(left[:10]), left[-1])
        self.assertEqual(left[-1]+right[-1], ts[36]-ts[16])
        self.assertEqual(opening_sites([ts], [8], drain=True)[8], (left[-2]/1000, left[-1]/1000))
        self.assertEqual(extra_words(DRAIN), 2*EXTRA)
        self.assertEqual(extra_words(ROUTER), 2*EXTRA+2048)

    def test_down_end_and_gate_join_are_separate(self):
        graph = {0: (-1, "old", ()), 1: (-1, "finish_short_expert", ()),
                 2: (-1, "accum_ordered", (1,)), 3: (-1, "read", (0, 2)),
                 5: (8, "sum", (2,)), 7: (-1, "query", (4, 6))}
        pairs = {"Hybrid": ((3, 4), 5, 6), "Low": ((7, 8), 9, 10), "Gate": ((11,), 9, 12)}
        times = {i: (i*1000, (i+1)*1000) for i in range(13)}
        times[1] = (1000, 8000)
        self.assertEqual(drain_grid_times(graph, times, pairs),
                         (7, -7, -5, -3, -5, -1, -3, 1, 3, -1, 5, 100))
        times[7] = (8000, 9000)
        self.assertEqual(drain_grid_times(graph, times, pairs)[-1], 0)

    def test_actual_route_path(self):
        graph = {1: (-1, "router_select_16_kernel", (0,)), 2: (-1, "route_tables_kernel", (1,)),
                 3: (-1, "prefetch_routed_pair", (2,)), 4: (-1, "early_short_expert", (2, 8))}
        path = router_path(graph, 0)
        self.assertEqual(path, (0, 1, 2, 3, 4))
        pairs = {"Input": ((), 5, 6)}
        times = {i: (i*1000, (i+1)*1000) for i in range(8)}
        times[0] = (5000, 7000)
        self.assertEqual(router_grid_times(times, path, pairs, 7),
                         (1, -1, 100, 2, 1, -4, -3, 1, 2, -5, -4, -4, -3))
        graph[0] = (-1, "router", (4, 5))
        graph[6] = (-1, "projection", (5,))
        pairs["Gate"] = ((), 3, 4)
        self.assertEqual(siblings(graph, times, pairs, 0), (-1, 0, 1, -1, 100, 1))
        graph[0] = (-1, "router", (3, 5))
        with self.assertRaisesRegex(ValueError, "second router parent"):
            siblings(graph, times, pairs, 0)

    def test_band_traffic_keeps_free_and_sampled_clocks_distinct(self):
        # 1 us between real stamps, 10 us reported by the separate counter run.
        ranks = [{i: (None, [j*1000 for j in range(12)]) for i in range(len(ARMS))}]*4
        samples = {i: [[10000]*3 + [ARMS[i]*1000000]*9]*4 for i in range(2, len(ARMS))}
        report = StringIO()
        with redirect_stdout(report):
            fold_bands(OPENING, samples, ranks, [0], 1)
        self.assertIn("Together opening 4.000 10.000 3.000 +3.000 +3.000 +3.000", report.getvalue())
        samples[3] = samples[3][1:]
        with self.assertRaises(ValueError), redirect_stdout(report):
            fold_bands(OPENING, samples, ranks, [0], 1)

    def test_reader_sweeps_charge_the_rest_of_the_graph(self):
        keys = range(2, len(ARMS))
        values = {"through next expert": {i: 470-ARMS[i] for i in keys},
                  "to attention sum": {i: 100+2*ARMS[i] for i in keys},
                  "whole graph": {i: 34+ARMS[i]/16 for i in keys}}
        for elapsed, rest, whole in reader_delta(values, 28, paired, 0, 2):
            self.assertAlmostEqual(elapsed, -0.168)
            self.assertAlmostEqual(rest, 0.293)
            self.assertAlmostEqual(elapsed+rest, whole)

    def test_opening_includes_latent_and_ends_at_next_entry(self):
        ts = [i*i for i in range(42)]
        spans = opening_times(ts, 8)
        self.assertEqual(spans[-3:], (ts[21]-ts[17], ts[23]-ts[17], ts[27]-ts[17]))
        self.assertEqual(sum(spans[:10]), spans[-1])
        self.assertEqual(spans[3], ts[21]-ts[20])
        self.assertEqual(opening_sites([ts, [v*3 for v in ts]], [8]),
                         {8: (spans[-2]/500, spans[-1]/500)})
        with self.assertRaises(ValueError):
            opening_times(ts[:25], 8)

    def test_opening_compares_readers_to_both_products(self):
        times = {1: (0, 1000), 2: (100, 3300), 3: (1200, 1800), 4: (2000, 3800),
                 5: (3500, 3900), 6: (4000, 6400), 7: (3800, 9900), 8: (6600, 9700)}
        sites = {"Hybrid": ([0, 1], -1, 2), "Low": ([3, 4], 5, 6), "Gate": ([7], 5, 8)}
        self.assertEqual(opening_leads(times, sites),
                         (2.3, 2.1, 100, -0.1, 0, 2.5, 2.8, -0.2, 100, 3.1))

    def test_gate_lead_can_increase_with_no_advance_in_the_reader(self):
        sites = {"Hybrid": ([0, 1], 2, 3), "Gate": ([4], 5, 6)}
        times = {2: (1100, 5100), 3: (1200, 6100), 4: (800, 6800), 6: (6200, 7200)}
        self.assertEqual(opening_grid_times(times, sites), (4.9, 1, -0.3, 5.1))
        times[6] = (6700, 7700)
        self.assertEqual(opening_grid_times(times, sites), (4.9, 1, -0.3, 5.6))

    def test_sectors_exclude_boundary_samples_and_reject_gaps(self):
        data = [f"{i} {i+1} {KEYS[0]}=2 {KEYS[1]}=1" for i in range(5002)]
        self.assertEqual(integrate("\n".join(data)), [320000, 160000])
        data[25] = data[24]
        with self.assertRaises(ValueError):
            integrate("\n".join(data))

    def test_successor_overlap_uses_last_reader_and_local_clock(self):
        times = {1: (100, 1200), 2: (90, 3000), 3: (200, 2000),
                 4: (500, 7000), 5: (2200, 5200)}
        times[6] = (5, 400)
        result = split_times(times, {"Input": ([1, 2], 3, 4), "Output": ([], 0, 6)}, 5)
        self.assertEqual(result, (1, 100, -1.5, 5, 3.2, -0.31))

    def test_load_order_excludes_predicated_gate_reads(self):
        ops = ["LDG.E", "ACQBULK", "LDG.E.U16", "LDG.E", "BAR.SYNC.DEFER_BLOCKING",
               "@!P1 LDG.E", "LDG.E.U16", "STL", "LDL.LU"]
        code = "\n".join(f"  /*{16*i:04x}*/     {op} R1" for i, op in enumerate(ops))
        self.assertEqual(counts(code), (1, 2, 1, 2))
        for bad in ("ACQBULK", "BAR.SYNC"):
            with self.assertRaises(ValueError):
                counts(code.replace(bad, "NOP"))

    def test_disjoint_segments_and_full_precision_post_gates(self):
        self.assertEqual(WORDS+EXTRA, 42536)
        self.assertEqual(WORDS+extra_words(OPENING), 42536)
        self.assertEqual(WORDS+extra_words(ENDPOINTS), 57920)
        self.assertEqual(WORDS+extra_words(FORK), 57920)
        self.assertEqual(extra_words(("Original", "NoReaders", "Late", "Early")), 0)
        stamps = [i*i for i in range(100)]
        m = 30
        output, reduction, after, gather, expert, front, total = times(stamps, m)
        self.assertEqual(front, output+reduction+after)
        self.assertEqual(total, front+gather+expert)
        self.assertEqual(total, stamps[71]-stamps[66])

    def test_resources_require_all_compiled_shapes(self):
        graphs = {i: (1, 1+i) for i in range(4)}
        rows = [f"FOLD_GRID 1 {g} {a} {1+g} 0 128 128 0 2"
                for g in graphs for a in (1, 2, 3)]
        resources(rows, 1, graphs, False)
        for bad in (rows[1:], rows+rows[:1], rows+["FOLD_ROW 1"],
                    [rows[0][:-1]+"0"]+rows[1:], [rows[0]+" 2"]+rows[1:]):
            with self.assertRaises(ValueError):
                resources(bad, 1, graphs, False)
        with self.assertRaises(ValueError):
            resources(rows, 1, graphs, True)

    def test_gaps_belong_to_original_replies(self):
        rank = {i: (None, [a, b]) for i, (a, b) in enumerate(
            [(10, 30), (35, 40), (240, 255), (263, 280)])}
        self.assertEqual(with_gaps([rank], 2), [{0: 5, 1: 0, 2: 8, 3: 0}])
        rank[1] = (None, [27, 40])
        with self.assertRaises(ValueError):
            with_gaps([rank], 2)

    def test_publish_variants_all_compute_the_prefix(self):
        steps = {1: ((0, 1, 1, 2), list(range(150, 300, 10)))}
        line = "FOLD_ROW 1 1 1 0 0 72 73 79 81 85 89"
        row_clocks([line], 1, steps, {0: 1}, [0], PUBLISH)
        with self.assertRaises(ValueError):
            row_clocks([line.replace("81", "0")], 1, steps, {0: 1}, [0], PUBLISH)

    def test_row_clock_requires_every_live_row(self):
        # Entry, delivery and next gather start are 70, 80 and 90.
        steps = {a: ((0, a, 1, 2), list(range(150, 300, 10))) for a in range(4)}
        rows = ["FOLD_ROW 3 1 1 0 0 72 75 79 0 0 0",
                "FOLD_ROW 3 2 2 0 0 74 73 79 0 84 87",
                "FOLD_ROW 3 3 3 0 0 74 73 79 76 84 88"]
        self.assertEqual(len(row_clocks(rows, 3, steps, {0: 1}, [0])), 3)
        for bad in (rows[1:], rows+rows[:1], rows[:2]+[rows[2].replace("76", "70")],
                    rows[:2]+[rows[2].replace("79", "81")],
                    rows[:2]+[rows[2].replace("88", "91")]):
            with self.assertRaises(ValueError):
                row_clocks(bad, 3, steps, {0: 1}, [0])

    def test_early_issue_still_waits_for_delivery(self):
        steps = {10: ((0, 3, 1, 2), list(range(150, 300, 10)))}
        line = "FOLD_ROW 2 10 3 0 0 72 74 81 83 85 89"
        row_clocks([line], 2, steps, {0: 1}, [0], SPLIT)
        for bad in (line.replace("81", "79"), line.replace("83", "86"),
                    line.replace("89", "93"), line.replace("72", "65")):
            with self.assertRaises(ValueError):
                row_clocks([bad], 2, steps, {0: 1}, [0], SPLIT)
