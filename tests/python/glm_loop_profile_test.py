"""Synthetic graph timelines for GLM loop verification profiling."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import glm_loop_profile as profile


class ProfileTest(unittest.TestCase):
    def test_boundaries_and_prefill(self):
        def span(start, count=103, width=6):
            yield start, start + 1, "spec_commit_kernel", 1
            for i in range(count):
                yield start + i + 1, start + i + 2, "exl3_moe_slot_gate_up_kernel", 54
                yield start + i + 1, start + i + 2, "exl3_moe_slot_down_kernel", 54
            for i, name in enumerate(["gate_rows", "blend_rows"] * 2 + ["save_loop_list"] * 7):
                yield start + 105 + i, start + 106 + i, name, 1
            yield start + 116, start + 118, "exl_logits_slice", width

        trace = list(span(0))[1:] + list(span(200)) + list(span(400, 102))
        trace += list(span(600, width=1)) + list(span(800))
        trace.append((920, 930, "exl3_moe_grouped_kernel", 1))
        trace += list(span(1000))
        self.assertEqual([(r, b[0][0], t) for r, b, t in profile.steps(trace)], [(6, 200, 400)])

        # Exact drafting projects the seven masks before the target.
        first = trace.index((200, 201, "spec_commit_kernel", 1))
        trace.insert(first + 1, (201, 202, "exl_logits_slice", 7))
        self.assertEqual([r for r, _, _ in profile.steps(trace)], [6])

    def test_overlap(self):
        timeline = [(0, 5, "reduce", 1), (2, 9, "l2_prefetch_kernel", 1),
                    (4, 6, "gemv", 1), (10, 20, "gemv", 1)]
        self.assertEqual(profile.partition(timeline, 12),
                         {"reduce": 4, "gemv": 3, "concurrent foreground": 1,
                          "l2_prefetch_kernel": 3, "gap": 1})

    def test_alignment(self):
        self.assertEqual(profile.align([2, 8], [8, 2, 8, 4]), 1)
        for observed in ([4, 2], [2, 8, 2, 8]):
            with self.assertRaises(ValueError):
                profile.align([2, 8], observed)

    def test_loop_payload(self):
        from types import SimpleNamespace
        visits = [SimpleNamespace(flat=[1, 2, 2, 1])] * 103
        from collections import Counter, defaultdict
        groups = defaultdict(Counter)
        times = {"gate_up": [1] * 103, "down": [2] * 103}
        gate, down = profile.xylo_payload(visits, times, groups)
        self.assertEqual(groups["gate_up", 3.5]["ns"], 80)
        self.assertEqual(groups["down", 3]["ns"], 112)
        self.assertEqual(sum(c["code"] for c in groups.values()), gate + down)
        # Two distinct experts on every visit, even across the repeated section.
        plane = 2 * 6144 * 512 // 8
        self.assertEqual(gate, plane * 2 * (11 * 1.5 + 12 * 2.5 + 80 * 3.5))
        self.assertEqual(down, plane * (11 * 1.5 + 12 * 2.5 + 56 * 3 + 24 * 3.5))

    def test_fit(self):
        base, row = profile.fit({2: [77, 79], 6: [114], 8: [132]})
        self.assertAlmostEqual(base, 60)
        self.assertAlmostEqual(row, 9)
