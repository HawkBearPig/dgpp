"""Check exact payload equivalence without touching model weights."""

import itertools
import unittest

from peer_plans import LAYERS, LOOP, plan


class PlansTest(unittest.TestCase):
    def test_budgets(self):
        scores = {i: list(range(256)) for i in LAYERS}
        for target, down, loop in itertools.product(
            (355, 400), (False, True), (False, True)
        ):
            recipe = plan(scores, target, down, loop)
            self.assertEqual(len(recipe), 75)
            region = []
            for i in LAYERS:
                pairs = recipe[str(i)]
                self.assertEqual(len(pairs), 256)
                self.assertEqual(pairs, sorted(pairs))
                self.assertTrue(all(3 <= g <= d <= 5 for g, d in pairs))
                region.append(sum(2 * g + d for g, d in pairs))
            self.assertEqual(sum(region) * 100, target * 57600)
            if loop:
                self.assertGreater(
                    min(region[i - 3] for i in LOOP),
                    max(region[i - 3] for i in LAYERS if i not in LOOP),
                )

    def test_incomplete_ranking(self):
        with self.assertRaises(ValueError):
            plan({}, 355, True, True)


if __name__ == "__main__":
    unittest.main()
