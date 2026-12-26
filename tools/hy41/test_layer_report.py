import unittest

import layer_report as layer


class LayerReportTest(unittest.TestCase):
    def records(self):
        for w, steps in layer.STEPS.items():
            for _ in range(2):
                yield f"HY41_LAYER layout 2 {w} 2292498432 334 82 {1068288*w}"
            for i in range(layer.REPEATS * steps):
                arm = layer.mode(i, steps)
                yield f"HY41_LAYER sample 2 {w} {i} {arm} {35 + arm} 0 -1 0"

    def test_counterbalance(self):
        data = layer.samples(self.records(), 2)
        for w, n in layer.STEPS.items():
            for p in range(n):
                order = [layer.mode(i, n) for i in range(p, n * layer.REPEATS, n)]
                self.assertEqual(order[0], -1)
                self.assertEqual(order[1:10], order[:9:-1])
                self.assertEqual(sorted(order[1:10]), list(range(9)))
                for a in range(9):
                    self.assertEqual(layer.position_mean(data[w], n, p, a), 35 + a)
            for a in range(9):
                for start in (1, 10):
                    predecessors = [layer.mode(r * n + p - 1, n)
                                    for r in range(start, start + 9) for p in range(1, 10)
                                    if layer.mode(r * n + p, n) == a]
                    self.assertEqual(sorted(predecessors), list(range(9)))

    def test_slow_rank_is_visible_in_mean_and_spread(self):
        n = layer.STEPS[8]
        data = layer.samples(self.records(), 2)[8]
        ranks = [data.copy() for _ in range(4)]
        ranks[2][layer.indices(n, 7, 0)[1]] += 32
        times, deltas, medians, spread = layer.arm_statistics(ranks, n, 0)
        self.assertEqual(len(times), 45)
        self.assertEqual(spread, 32)
        self.assertEqual(deltas[6], 3)
        self.assertEqual(medians, [-1] * 4)
        self.assertEqual(sum(d < 0 for d in deltas), 44)

    def test_wait_release_first_and_last(self):
        n = layer.WAIT_STEPS[1]
        modes = layer.WAITS
        # Deliberately use different effects in each context. Include
        # a position effect large enough to reveal any mispairing.
        cost = [25, 30, 12, *range(29, 23, -1), *range(14, 26, 2)]
        lines = ["HY41_LAYER layout 1 1 2292498432 334 82 1068288"] * 2
        for i in range(n * (1 + 2 * len(modes))):
            arm = layer.mode(i, n, modes)
            lines.append(f"HY41_LAYER sample 1 1 {i} {arm} {cost[arm] + 100 * (i % n)} 0 -1 0")
        data = layer.samples(lines, 1, modes, layer.WAIT_STEPS)[1]
        results = list(layer.wait_effects([data] * 4, n))
        for i, name in enumerate(layer.GROUPS, 1):
            self.assertEqual(results[2*i - 2], (name, "First", i, i, 90, i, i))
            self.assertEqual(results[2*i - 1], (name, "Last", 2*i, 2*i, 90, 2*i, 2*i))
        with self.assertRaises(ValueError):
            layer.samples(lines, 1)

    def test_invalid_run(self):
        lines = list(self.records())
        for i, change in [(0, "layout 2 1 2292498432 335 82 1068288"),
                          (2, "sample 2 1 0 0 31 0 -1 0"),
                          (3, "sample 2 1 1 -1 nan 0 -1 0"),
                          (-1, "sample 2 8 892 1 50 1 37 2147483648")]:
            bad = lines.copy()
            bad[i] = "HY41_LAYER " + change
            with self.assertRaises(ValueError):
                layer.samples(bad, 2)
        with self.assertRaises(ValueError):
            layer.samples(lines[:-1], 2)
        with self.assertRaises(ValueError):
            layer.samples(lines, 0)
