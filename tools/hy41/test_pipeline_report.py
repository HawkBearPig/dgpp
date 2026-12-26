"""CPU checks for the live scheduling and placement diagnostic."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pipeline_report import (EXPERTS, LAYERS, MODES, STEPS, arm, fit_layer, paired,
                             placement, read_rank, selections)


class PipelineTest(unittest.TestCase):
    def test_mirror_pairing_cancels_token_lengths_and_drift(self):
        steps = 47
        values = []
        for step in range((2 * len(MODES) + 1) * steps):
            repeat, pos = divmod(step, steps)
            values.append(20 * pos + 2 * repeat + 3 * arm(step, steps))
        samples = list(paired(values, steps))
        self.assertEqual(len(samples), steps - 2)
        for modes in samples:
            for mode, (first, second) in enumerate(modes):
                self.assertEqual((first + second) / 2, 3 * mode)

    def test_union_charges_shared_experts_once(self):
        one = list(range(16))
        data = selections(one * 8 * LAYERS, 8)
        self.assertTrue(all(len(active) == 16 for active in data))
        mixed = selections((one + list(range(1, 17))) * LAYERS, 2)
        self.assertTrue(all(len(active) == 17 for active in mixed))
        with self.assertRaises(ValueError):
            selections([0] * 16 * LAYERS, 1)
        with self.assertRaises(ValueError):
            selections((one[:-1] + [512]) * LAYERS, 1)

    def test_placement_counts_slowest_group_per_layer(self):
        routes = [(set(range(16)), set(range(16, 32)))] * 3
        work = placement(routes, 4)
        self.assertEqual(work["TP4"], 32)
        self.assertEqual(work["striped"], 32)
        self.assertEqual(work["block"], 128)
        self.assertEqual(work["fitted"], 32)
        self.assertEqual(Counter(fit_layer([set(range(128))], 4)),
                         Counter({g: EXPERTS // 4 for g in range(4)}))

    def test_missing_or_reordered_calls_fail(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "serve_r0.log"
            n = STEPS[1]
            ids = " ".join(map(str, list(range(16)) * LAYERS))
            full = [f"HY41_PIPE time 0 1 {i} {arm(i, n)} 25 24" for i in range(n * 11)]
            full += [f"HY41_PIPE routes 0 1 {i} {ids}" for i in range(n)]
            path.write_text("\n".join(full))
            self.assertEqual(len(read_rank(path.parent, 0)[0][1]), n * 11)
            for bad in (full[:-1], full[1:], full + ["HY41_PIPE mismatch 0 1 0 1"]):
                path.write_text("\n".join(bad))
                with self.assertRaises(ValueError):
                    read_rank(path.parent, 0)
