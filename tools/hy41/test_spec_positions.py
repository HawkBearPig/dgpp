import unittest
from itertools import product

from spec_positions import Step, advances, continuation, parse, reconcile
from test_spec_policy import phase


class PositionsTest(unittest.TestCase):
    def test_rank_and_greedy_verdict(self):
        line = "SPEC_POSITION 2 0 0 6 -1 3 100 1 2 3 0x1p-1 0x2p+1 -1 -1 -1 -1 1 9 -1 -1"
        pos = parse([line], 2)[0, 0]
        self.assertEqual(pos.confidence, (.5, 4., -1.))
        self.assertEqual(pos.emitted, (1, 9))
        for bad in ([line, line], [line.replace("1 9", "1 2")], [line.replace("1 9", "2 9")],
                    [line.replace("0x1p-1", "inf")], [line.replace("2 0 0", "1 0 0")]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse(bad, 2)

    def test_match_requires_bonus_position(self):
        tokens = (1, 2, 3, 4)
        full = [Step(4-i, 0, 1, (i+1, i+2, i+3), (), (), (i+1,)) for i in range(4)]
        self.assertEqual(advances(full, tokens), [3, 2, 1, 0])
        with self.assertRaises(ValueError):
            advances(full[1:], tokens)
        case = ("code", 0, 5)
        reply = phase(case)
        reply["engine"].update(decode_steps=4, decode_rows=4,
                               spec_decode=dict(attempts=[0]*3, accepts=[0]*3))
        self.assertEqual(reconcile(case, reply, full, True), tokens)
        reply["engine"]["spec_decode"]["attempts"][0] = 1
        with self.assertRaises(ValueError):
            reconcile(case, reply, full, True)

    def test_shorter_prefix_can_win(self):
        # At zero two drafts match. Skipping the second reaches offset
        # two where a four-token advance can finish the reply in one step.
        m = [2, 0, 3, 0, 0, 0]
        v, k = continuation(m, (28., 32., 36., 40.))
        self.assertEqual((k[0], v[0]), (1, 72.))
        self.assertEqual(continuation(m, (28., 32., 36., 40.), k)[0], v)
        self.assertEqual(continuation(m, (28., 32., 36., 40.), m)[0][0], 120.)

    def test_compare_with_exhaustive_search(self):
        costs = [28., 32., 36., 40.]
        for matches in product(range(4), range(3), range(2), [0]):
            choices = product(range(4), repeat=4)
            best = min(continuation(matches, costs, policy)[0][0] for policy in choices)
            self.assertEqual(continuation(matches, costs)[0][0], best)
        for bad in ([2, 0], [-1, 0], [0, 1]):
            with self.assertRaises(ValueError):
                continuation(bad, costs)


if __name__ == "__main__":
    unittest.main()
