"""Reject changes to the controlled consumer experiment."""

import unittest

from spec_fold import COMPACT, projection_plan
from spec_relay_sass import sections


def fake_kernel(side, compact):
    code = f"Function : relay_projection_kernelILb{side}ELb{compact}EEE\n"
    ops = (["LDG.E"] * (1 if compact else 7) + ["LDG.E.128"] * 56 + ["ACQBULK"]
           + ["LDG.E.128"] * 32 + ["HMMA.16816.F32.BF16"] * 64 + ["STG.E"])
    return code + "".join(f"/*{j:04x}*/ {op} R1 ; /* 0xabcdef */\n" for j, op in enumerate(ops))


class RelayTest(unittest.TestCase):
    def test_compiled_split(self):
        text = "".join(fake_kernel(i, j) for i in range(2) for j in range(2))
        self.assertEqual(sections(text)["CompactLow"][0], (155, 1, 0, 0))
        for changed in (text.replace("LDG.E.128", "STG.E.128", 1),
                        text.replace("ACQBULK", "NOP", 1),
                        text.replace("HMMA.", "NOP.", 1),
                        text + fake_kernel(0, 0)):
            with self.assertRaises(ValueError):
                sections(changed)

    def test_both_edges_and_decoder(self):
        lines = []
        for arm in range(4):
            for side in range(2):
                change = 2 + side if arm & (1 << side) else 0
                shape = ("50 96", "72 192") if change else ("13 128", "48 96")
                lines.append(f"ISSUE_RELAY 0 0 8 {arm} {side} {change} 1 1 "
                             f"{shape[side]} 160 0 2")
        projection_plan(lines, 0, {0: 3}, [8], COMPACT)
        for bad in (lines[-1].replace(" 3 1 1 72", " 3 1 2 72"),
                    lines[-1].replace(" 3 1 1 72", " 1 1 1 72"),
                    lines[-1].replace("160 0", "160 8")):
            with self.assertRaises(ValueError):
                projection_plan(lines[:-1] + [bad], 0, {0: 3}, [8], COMPACT)

    def test_pressure_requires_every_pair(self):
        from spec_residual_pressure import parse
        lines = ["Layer Rank Site Width Delay_ns Data Wide Native_us Relay_us Compact_us"]
        lines.extend(f"2 {r} {site} {width} {delay} {mode} {wide} 30 33 25"
                     for r in range(4) for site, delay in (("Low", 14000), ("Input", 7000))
                     for width in range(1, 5) for mode in range(10) for wide in range(2))
        count, groups = parse(lines)
        self.assertEqual(count, 640)
        self.assertEqual(groups["Input", 7000, 8, 1][0][-2:], (3, -5))
        for bad in (lines[:-1], lines+[lines[-1]], lines[:-1]+[lines[-1].replace("33", "nan")]):
            with self.assertRaises(ValueError):
                parse(bad)

    def test_expert_join_preserves_overlap(self):
        from spec_issue_trace import next_expert_path, next_expert_times
        graph = {2: (-1, "route_tables_kernel", (9,)),
                 1: (-1, "unpack_kernel", (0,)), 4: (-1, "early_short_expert", (2, 1)),
                 5: (-1, "finish_short_expert", (3, 4)), 6: (-1, "accum_ordered_vec", (5,)),
                 7: (9, "latent", (6,))}
        route = (8, 9, 2, 3, 4)
        path = next_expert_path(graph, route, 0, 7)
        times = [(0, 11000), (12000, 14200), (13100, 15000), (14200, 19000),
                 (14600, 30000), (30200, 35500), (36500, 38100), (39000, 41000)]
        result = next_expert_times(times, path)
        self.assertEqual(result[2], 100)
        self.assertEqual(result[5], -0.4)
        self.assertAlmostEqual(sum(result[4:-1]), result[-1])
        graph[5] = (-1, "finish_short_expert", (4,))
        with self.assertRaises(ValueError):
            next_expert_path(graph, route, 0, 7)

    def test_later_reduction_does_not_advance_the_expert_reader(self):
        from spec_issue_trace import from_delivery, value_times
        times = [(0, 1000), (1100, 3000), (4500, 5000), (4500, 5100),
                 (5000, 6000), (6000, 6300), (6300, 6600), (6700, 7900),
                 (7500, 8000), (8000, 9800), (9900, 11000), (11100, 11200)]
        pairs = {"Output": ((), 0, 1), "Input": ((), 2, 3)}
        route = (4, 5, 6, 7, 9)
        expert = (8, None, 6, 7, 9, 10, None, 11)
        first = from_delivery(times, 4000, pairs, route, expert)
        later = from_delivery(times, 4400, pairs, route, expert)
        self.assertAlmostEqual(first[6]-later[6], 0.4)
        self.assertEqual(value_times(times, 4000, pairs, expert), (2, 3, 5.7, 7, 8.8, 10.1))
        self.assertEqual(value_times(times, 4400, pairs, expert), (2, 3.4, 5.7, 7, 8.8, 10.1))

    def test_supplement_only_on_matching_arm(self):
        from spec_issue_trace import auxiliary_readers
        lines = ["ISSUE_AUX 2 0 13 2 4 1 1769472", "ISSUE_AUX_NODE 2 0 13 2 167"]
        steps = {0: ((0, 1, 1, 2), []), 1: ((0, 2, 2, 3), [])}
        extras = dict.fromkeys(steps, set())
        nodes = auxiliary_readers(lines, 2, steps, extras, True)
        self.assertEqual(extras, {0: set(), 1: {167}})
        self.assertEqual(nodes[0, 2], {13: 167})
        for bad in (lines[:1], lines[1:], lines+lines[1:]):
            with self.assertRaises(ValueError):
                auxiliary_readers(bad, 2, steps, extras, True)
