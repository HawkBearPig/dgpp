"""Check speculative graph accounting independently of GPU clocks."""

from collections import Counter
import unittest

import spec_counters
from spec_report import (check_hybrid_counts, intervals, paired_savings, parse, same_scalar_work,
                         summary, timing_cost)


def layout(slots, rows):
    target = [-1728, 3072, 3072]
    for layer in range(41):
        if layer in (0, 5, 12, 23):
            target.extend((1536, -3072))
        target.extend((-1728 if layer % 4 == 0 else -1600, 3072, -3072, 1536, -3072))
    draft = [-3072] + [-4800, 9216, 9216] * 5 + [-3072, 36] * 3
    return [v * rows for v in target] + [3068 * rows + 36] + [v * slots for v in draft]


def step(start=62, end=65, arm=0, index=0):
    times = " ".join(map(str, range(2, 480)))
    return f"SPEC_STEP 0 1 {index} {arm} {start} {end} 1 480 {times}"


class SpecReportTest(unittest.TestCase):
    def test_hybrid_counts_all_scalar_and_no_others(self):
        graphs = {i: (1, i, ()) for i in range(1, 5)}
        graphs[5] = (2, 4, ())
        lines = [f"SPEC_HYBRID_OUTPUTS 2 {i} 41" for i in range(1, 5)] + ["SPEC_HYBRID_OUTPUTS 2 5 0"]
        check_hybrid_counts(lines, 2, graphs)
        for bad in (lines[1:], lines + lines, lines[:-1] + ["SPEC_HYBRID_OUTPUTS 2 5 41"]):
            with self.assertRaises(ValueError):
                check_hybrid_counts(bad, 2, graphs)
        with self.assertRaises(ValueError):
            check_hybrid_counts(lines[1:], 2, {i: g for i, g in graphs.items() if i > 1})

    def test_whole_request_includes_edge_graphs_and_gaps_without_pulses(self):
        class CounterTrace:
            def at(self, t):
                return t * t

        rows = {i: [100*i, 100*i + 75] for i in range(8)}
        rows[7][-1] += 10
        convert = lambda t: t + 7
        self.assertEqual(spec_counters.complete_burst(rows, 4, CounterTrace(), convert),
                         (375, 385, 792**2 - 407**2))
        del rows[1]
        with self.assertRaises(ValueError):
            spec_counters.complete_burst(rows, 4, CounterTrace(), convert)

    def test_matched_savings_include_gather_and_reduction(self):
        before = dict(Graph=40, LowGather=1, Sliding=7, AttnSum=1)
        after = dict(Graph=39, LowGather=2, Sliding=5, AttnSum=1.5)
        graph, attention = paired_savings([{0: [before] * 8, 1: [after]},
                                           {0: [after], 1: [before, after]}], 0, 1)
        self.assertEqual(graph, [1, -.5])
        self.assertEqual(attention, [.5, -.25])

    def test_target_and_draft_use_different_row_counts(self):
        for slots, rows in ((1, 1), (1, 4), (4, 7), (8, 30), (8, 32)):
            values = layout(slots, rows)
            names = intervals(slots, rows, values)
            self.assertEqual(len(names), 479)
            self.assertEqual(names[432:436], ["Head", "Verifier", "Stage", "Fusion"])
            self.assertEqual(names[466:470], ["DraftHead", "CorrGather", "Correct", "Winner"])
            self.assertEqual(Counter(names)["Correct"], 3)
            self.assertEqual(Counter(names)["DraftMLP"], 5)
            self.assertEqual(Counter(names)["Experts"], 41)
            values[218] -= 1
            with self.assertRaisesRegex(ValueError, "DFly"):
                intervals(slots, rows, values)

    def test_scalar_and_batch_records(self):
        header = "SPEC_SHAPE 0 1 1 4 " + " ".join(map(str, layout(1, 4)))
        _, records = parse([header, step(arm=2)], 0)
        self.assertEqual(records[0][0], (1, 2, 62, 65))
        self.assertEqual(list(records[0][1]), list(range(1, 481)))
        for bad in (step(end=67), step(start=65), step(index=1), step(arm=4),
                    step().replace("1 480 ", "1 460 ")):
            with self.assertRaises(ValueError):
                parse([header, bad], 0)
        with self.assertRaises(ValueError):
            parse([header, step(), step()], 0)
        with self.assertRaises(ValueError):
            parse([header, step()], 1)
        batch = "SPEC_SHAPE 0 1 8 20 " + " ".join(map(str, layout(8, 20)))
        parse([batch, step(-1, -1)], 0)
        with self.assertRaises(ValueError):
            parse([batch, step(-1, -1, 2)], 0)

    def test_counter_cost_uses_only_target_exchanges(self):
        ranks = []
        for r in range(4):
            ts = [(j + 1000 * r) * 1000000 for j in range(480)]
            ranks.append({3: (None, ts)})
        self.assertEqual(timing_cost(ranks, 3, 1),
                         {"Graph": 479., "ModelExchanges": 216., "Verifier": 1., "Draft": 45.})

    def test_count_only_committed_tokens(self):
        # The cursor can advance four even when only three tokens are requested.
        e = dict(prompt_tokens=62, prompt_tokens_computed=62, decode_steps=1,
                 decode_rows=1, step_ms=40, decode_tokens=3, prefill_ms=200,
                 spec_decode=dict(attempts=[1, 1, 1], accepts=[1, 1, 1]))
        usage = dict(prompt_tokens=62, completion_tokens=4, prompt_tokens_details={"cached_tokens": 0})
        p = dict(engine=e, requests=[dict(status=200, prompt_sha256="a", text="ok", usage=usage)])
        self.assertEqual(summary([p])[:7], (75, .2, 40, 3, 1, 1, 3))
        p["concurrency"] = 1
        sequence = [(1, 4, 0, 62, 66)]
        self.assertTrue(same_scalar_work((p, sequence), (p, sequence)))
        for drift in ((1, 3, 0, 62, 65), (1, 4, 1, 62, 66), (1, 4, 0, 62, 65)):
            self.assertFalse(same_scalar_work((p, sequence), (p, [drift])))
        e["spec_decode"]["attempts"][-1] = 0
        with self.assertRaises(ValueError):
            summary([p])
        e.pop("spec_decode")
        with self.assertRaises(ValueError):
            summary([p])


class SpecCountersTest(unittest.TestCase):
    def test_same_interior_steps_across_boots(self):
        usage = dict(prompt_tokens=62, completion_tokens=5, prompt_tokens_details={"cached_tokens": 0})
        req = dict(status=200, prompt_sha256="a", text="ok", usage=usage)
        spec = dict(attempts=[4, 3, 1], accepts=[0, 0, 0])
        e = dict(prompt_tokens=62, prompt_tokens_computed=62, decode_steps=4,
                 decode_rows=4, decode_tokens=4, spec_decode=spec)
        p = dict(concurrency=1, engine=e, requests=[req])
        layouts = [["Model", "Between"]] * 4
        path = [2, 3, 3, 4]

        def boot(rows, cost):
            return (p, rows), [{5: (None, [t, t + cost]), 6: (None, [t + 7000000])}
                               for t in (0, 100, 200, 300)]

        delta = spec_counters.savings(boot(path, 6000000), boot(path, 5000000), layouts)
        self.assertEqual(delta, {"Model": [1.], "Between": [-1.], "Total": [0.]})
        with self.assertRaisesRegex(ValueError, "different speculative work"):
            spec_counters.savings(boot(path, 1), boot(path[::-1], 1), layouts)

    def test_phase_groups_partition_every_interval(self):
        for rows in range(1, 5):
            shape = (1, rows, layout(1, rows))
            names = spec_counters.layout(shape, False)
            self.assertEqual(len(names), 480)
            self.assertEqual(names[433], "Verifier")
            self.assertEqual(names[-1], "Between")
            counts = Counter(names)
            self.assertEqual(counts["Experts"], 41)
            self.assertEqual(counts["Attention"], 42)
            self.assertEqual(counts["Exchange"], 216)
            self.assertEqual(counts["Draft"], 45)
            self.assertEqual(spec_counters.layout(shape, True)[:-1], intervals(*shape))

    def test_require_position_matches_even_when_totals_agree(self):
        graphs = {r: (1, r, layout(1, r)) for r in (2, 3, 4)}

        def sample(widths):
            attempts = [sum(w > i for w in widths) for i in (1, 2, 3)]
            e = dict(prompt_tokens=62, prompt_tokens_computed=62, decode_steps=4,
                     decode_rows=4, step_ms=159, decode_tokens=4, prefill_ms=200,
                     spec_decode=dict(attempts=attempts, accepts=[0, 0, 0]))
            usage = dict(prompt_tokens=62, completion_tokens=5, prompt_tokens_details={"cached_tokens": 0})
            req = dict(status=200, prompt_sha256="a", text="ok", usage=usage)
            return dict(concurrency=1, engine=e, requests=[req])

        def match(last):
            widths = [[3, 3, 4, 4], [2, 3, 4, 4], last]
            bursts = [sample(w) for w in widths]
            steps = {i: ((w, 0, 62 + i % 4, 63 + i % 4), [])
                     for i, w in enumerate(sum(widths, []))}
            return spec_counters.match(graphs, steps, bursts, bursts[0])

        self.assertEqual(match([2, 3, 4, 4]), 4)
        for changed in ([3, 3, 4, 4], [3, 2, 4, 4]):
            with self.assertRaisesRegex(ValueError, "unmatched"):
                match(changed)

    def test_conditioning_burst_excluded_from_calibration(self):
        lines = [f"CALIBRATE 0 1 {i} {i+10} {i+11}" for i in (0, 4, 8)]
        lines += [f"PULSES 0 1 {i} {i+100}" for i in (0, 3, 4, 7, 8, 11)]
        steps = {i: (None, [i]) for i in range(12)}
        data = spec_counters.calibration(lines, 0, steps, 4)
        self.assertEqual(data[1, "PHASES"][0], [4])
        self.assertEqual(data[1, "CALIBRATE"][4], [18, 19])
        self.assertEqual(data[1, "PULSES"][7], [111])
        for bad in (lines[:-1], lines + lines[:1], [lines[0].replace("0 1", "1 1"), *lines[1:]]):
            with self.assertRaises(ValueError):
                spec_counters.calibration(bad, 0, steps, 4)
