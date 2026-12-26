import unittest
from pathlib import Path
from unittest.mock import patch

from spec_paths import counterbalance, matched_projections, paired_sweep, segments, split_pairs, sweep
from spec_policy import corpus
from test_spec_policy import phase
from test_spec_report import layout


def run(advances):
    n = len(advances)
    usage = dict(completion_tokens=7, prompt_tokens=10, prompt_tokens_details={"cached_tokens": 0})
    request = dict(status=200, prompt_sha256="code", text="same", usage=usage)
    engine = dict(prompt_tokens=10, prompt_tokens_computed=10, decode_steps=n, decode_rows=n,
                  decode_tokens=6)
    reply = dict(engine=engine, requests=[request])
    path = []
    start = 10
    for length in advances:
        path.append(((1, 4, layout(1, 4)), start, start + length))
        start += length
    ranks = [[(None, [r+500*i+j for j in range(480)]) for i in range(n)] for r in range(4)]
    return (reply, path), ranks


class SpecPathsTest(unittest.TestCase):
    @patch("spec_paths.match", return_value=[(("code", 0, 7), None, None)])
    def test_distinguish_initial_width_from_later_divergence(self, _):
        a, b = run([3, 3]), run([3, 3])
        for (reply, _), _ in (a, b):
            reply["concurrency"] = 1
            reply["engine"]["spec_decode"] = dict(attempts=[2, 2, 2], accepts=[2, 2, 0])
        self.assertEqual(matched_projections([[a]], [[b]]), ([[a]], [[b]]))
        b[0][1][0] = ((1, 3, layout(1, 3)), 10, 13)
        b[0][0]["engine"]["spec_decode"]["attempts"][-1] = 1
        with patch("builtins.print"):
            self.assertEqual(matched_projections([[a]], [[b]]), ([[]], [[]]))
        b[0][1][1] = ((1, 3, layout(1, 3)), 13, 16)
        with self.assertRaisesRegex(ValueError, "beyond initial"):
            matched_projections([[a]], [[b]])

    @patch("spec_paths.last_session")
    @patch("spec_paths.phases")
    @patch("spec_paths.rank_data")
    def test_hybrid_must_match_every_step_and_request(self, recorded, phases, logs):
        (reply, path), ranks = run([3, 3])
        reply["engine"]["spec_decode"] = dict(attempts=[2, 2, 2], accepts=[2, 2, 0])
        reply["concurrency"] = 1
        phases.return_value = [reply, reply]
        labels = (0, 1, 1, 0)
        tables = [{i: ((0, labels[i//2]*2, *path[i % 2][1:]), rank[i % 2][1]) for i in range(8)}
                  for rank in ranks]
        recorded.return_value = {0: path[0][0]}, tables

        def markers(file):
            rank = int(file.stem[-1])
            return "\n".join([f"SPEC_STAGED {rank} 0 4 41 82", f"SPEC_STAGE_HYBRID {rank} 0"] +
                              [f"SPEC_POLICY {rank} {i} {i//2} {labels[i//2]}" for i in range(8)])

        logs.side_effect = markers
        self.assertEqual(len(paired_sweep(Path("trace"), hybrid=True)), 2)
        for table in tables:
            table[4] = (0, 0, 10, 13), table[4][1]
        with self.assertRaisesRegex(ValueError, "unexpected kernel"):
            paired_sweep(Path("trace"), hybrid=True)
        for table in tables:
            table[4] = (0, 2, 11, 14), table[4][1]
        with self.assertRaisesRegex(ValueError, "speculative path"):
            paired_sweep(Path("trace"), hybrid=True)

    def test_counterbalance_requires_same_prompt_and_opposite_order(self):
        def group():
            return [((phase(case), []), []) for case in corpus(True)]

        first = [[[None] * 45, group()] for _ in range(2)]
        repeat = [[group()] for _ in range(2)]
        self.assertEqual(len(counterbalance(first, repeat)), 32)
        first[0][0].pop()
        with self.assertRaisesRegex(ValueError, "opposite"):
            counterbalance(first, repeat)
        first[0][0].append(None)
        for arm in repeat:
            arm[0][0][0][0]["requests"][0]["text"] = "changed"
        with self.assertRaisesRegex(ValueError, "completion changed"):
            counterbalance(first, repeat)

    def test_alternate_pairs_across_sweeps_and_verify_every_step(self):
        old, new = run([3, 3]), run([1, 2, 3])
        groups = [[old, new], [new, old]]
        labels = [(r, arm) for r, arm in enumerate([0, 1, 1, 0]) for _ in range(2 + arm)]
        markers = dict(enumerate(labels))
        self.assertEqual(split_pairs(groups, markers), [[[old], [old]], [[new], [new]]])
        with self.assertRaises(ValueError):
            split_pairs([[old, new, old]], markers)
        for index in [0, 3, 9, 10]:
            changed = dict(markers)
            changed[index] = 0, 1
            with self.subTest(index=index), self.assertRaises(ValueError):
                split_pairs(groups, changed)

    def test_shared_offsets_and_terminal_clip(self):
        # Three committed tokens in the final step of each path. One path
        # advances by four before clipping. Both end at output offset six.
        spans = list(segments(run([3, 4]), run([1, 2, 3])))
        self.assertEqual([(s, t) for s, t, _, _ in spans], [(0, 3), (3, 6)])
        self.assertEqual([(a["Passes"], b["Passes"]) for _, _, a, b in spans], [(1, 2), (1, 1)])
        for arm, n in [(2, 2), (3, 3)]:
            self.assertEqual(sum(p[arm]["Total"] for p in spans), (500*n - 21)*4)
            self.assertEqual(sum(p[arm]["Experts"] for p in spans), 41*n*4)
            self.assertEqual(sum(p[arm]["Between"] for p in spans), 21*(n-1)*4)

    def test_require_full_matched_reply(self):
        for lengths in ([3, 2], [3, 3, 1], [2, 5]):
            with self.subTest(lengths=lengths), self.assertRaises(ValueError):
                list(segments(run([3, 3]), run(lengths)))
        changed = run([3, 3])
        changed[0][0]["requests"][0]["text"] = "different"
        with self.assertRaisesRegex(ValueError, "different committed work"):
            list(segments(run([3, 3]), changed))

    @patch("spec_paths.phases")
    @patch("spec_paths.rank_data")
    def test_join_both_sweeps_in_load_order(self, recorded, phases):
        (reply, path), ranks = run([3, 3])
        reply["engine"]["spec_decode"] = dict(attempts=[2, 2, 2], accepts=[2, 2, 0])
        phases.return_value = [reply]
        tables = [{i: ((0, 0, *path[i % 2][1:]), rank[i % 2][1]) for i in range(4)}
                  for rank in ranks]
        recorded.return_value = {0: path[0][0]}, tables
        first, second = sweep(Path("trace"))
        self.assertEqual(first[0][0], (reply, path))
        self.assertEqual(second, first)
        reply["engine"]["spec_decode"]["attempts"][2] -= 1
        with self.assertRaisesRegex(ValueError, "depth statistics"):
            sweep(Path("trace"))


if __name__ == "__main__":
    unittest.main()
