from dataclasses import replace
import unittest

from spec_continuation import COST, decide, features, width_time
from spec_positions import Step
from test_spec_policy import phase


class ContinuationTest(unittest.TestCase):
    step = Step(20, 2, 3, (5, 1, 2), (5., 4., 3.), (1., 2., 3.), (5, 1, 7))

    def test_only_committed_history_and_proposals(self):
        prefix = (1, 2, 3, 4, 5, 1, 2, 3, 4, 6, 1, 2, 3, 4)
        obs = list(features(prefix, self.step))
        self.assertEqual([x[-3:] for x, _ in obs], [(1, 4, 4), (3, 4, 0), (3, 4, 0)])
        changed = replace(self.step, selected=0, rows=1, emitted=(77,))
        self.assertEqual(obs, list(features(prefix, changed)))
        self.assertEqual(decide(prefix, self.step), decide(prefix, changed))

    def test_conditional_survival(self):
        # With conditional probability 1/2, each extra draft has half
        # the expected value of the preceding one. Each costs 4–5 ms.
        for value, expected in [(8., 0), (12., 1), (24., 2), (40., 3)]:
            with self.subTest(value=value):
                self.assertEqual(decide([1], self.step, (0.,)*8, (value,) + (0.,)*5), expected)

    def test_preserve_initial_and_terminal_decisions(self):
        self.assertEqual(decide([], replace(self.step, selected=-1)), -1)
        self.assertEqual(decide([9], replace(self.step, remaining=4, selected=0)), 0)

    def test_price_every_verified_row(self):
        reply = phase(("code", 0, 8))
        reply["engine"]["spec_decode"].update(attempts=[3, 2, 1], accepts=[2, 1, 0])
        self.assertAlmostEqual(width_time(reply), sum(COST))


if __name__ == "__main__":
    unittest.main()
