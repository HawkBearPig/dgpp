import unittest
from unittest.mock import patch

from spec_suffix import ARMS, ORDER, check_markers, check_schedule, pairs


STEPS = 40


class SpecSuffixTest(unittest.TestCase):
    def setUp(self):
        self.graphs = {0: (1, 1, []), 1: (1, 3, []), 2: (2, 4, [])}
        phase = {"engine": {"decode_steps": STEPS, "decode_tokens": 80, "decode_rows": STEPS,
                            "spec_decode": {}, "prompt_tokens_computed": 9, "prompt_tokens": 9},
                 "concurrency": 1, "requests": [{"status": 200, "text": "output", "prompt_sha256": "x",
                  "usage": {"prompt_tokens_details": {"cached_tokens": 0}, "completion_tokens": 81,
                            "prompt_tokens": 9}}]}
        self.replies = [phase] * len(ARMS)
        self.steps = {b * STEPS + k: ((1, a, 9 + k * 2, 11 + k * 2), [0])
                      for b, a in enumerate(ARMS) for k in range(STEPS)}

    def test_require_all_eligible_graphs_once(self):
        mark = "SPEC_SUFFIX 2 1 3 41"
        check_markers([mark], 2, self.graphs)
        for bad in ([], [mark, mark], [mark[:-1] + "0"], [mark.replace("2 1", "1 1")]):
            with self.assertRaises(ValueError):
                check_markers(bad, 2, self.graphs)

    def test_record_second_reply_and_reject_schedule_or_cursor_differences(self):
        self.steps[2] = ((0, 0, 13, 14), [])
        path = check_schedule(self.graphs, self.steps, self.replies)
        self.assertEqual(path[2], (self.graphs[1], 13, 15))
        for bad in ((1, 1, 13, 15), (1, 0, 13, 16), (0, 0, 13, 14)):
            self.steps[2 * STEPS + 2] = (bad, [])
            with self.assertRaises(ValueError):
                check_schedule(self.graphs, self.steps, self.replies)
        with self.assertRaises(ValueError):
            check_schedule(self.graphs, self.steps, self.replies[:-1])

    def test_reverse_sweeps_and_matched_positions(self):
        for j in (0, 2):
            self.assertEqual(ORDER[j], ORDER[j+1][::-1])
        for j in range(4):
            self.assertEqual(sorted(row[j] for row in ORDER), list(range(4)))
        path = check_schedule(self.graphs, self.steps, self.replies)
        steps = {i: (None, [i*10000 + n + t[0][1] * n for n in range(42)]) for i, t in self.steps.items()}
        with patch("spec_suffix.intervals", return_value=["Experts"] * 41):
            matched = list(pairs(path, [steps] * 4))
        self.assertEqual(len(matched), 148)
        for skipped, sweep, group in matched:
            self.assertEqual(skipped, 1)
            for arm in ORDER[sweep]:
                self.assertEqual(group[arm], (.01, 41 * (arm + 1) / 1e6))

    def test_period_follows_recorded_cold_replies(self):
        n = 43
        self.replies[0]["engine"]["decode_steps"] = n
        steps = {b*n+k: ((1, a, 9+k*2, 11+k*2), [0])
                 for b, a in enumerate(ARMS) for k in range(n)}
        self.assertEqual(len(check_schedule(self.graphs, steps, self.replies)), n)
        with self.assertRaises(ValueError):
            check_schedule(self.graphs, self.steps, self.replies)


if __name__ == "__main__":
    unittest.main()
