import math
import unittest
from dataclasses import replace
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from spec_crossover import packed_program, packed_trace, request, schedule, verify_packed
from spec_positions import Step, advances, check_forecasts, continuation, parse, prediction_errors, reconcile
from test_spec_policy import phase


class PositionsTest(unittest.TestCase):
    def test_replay_requires_matching_rank_observations_and_operation_streams(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rank in range(4):
                log = root / f"serve_r{rank}.log"
                ops = root / f"serve_rank{rank}.ops"
                ops.write_bytes(b"same operations")
                log.write_text(f"SPEC_ANCHOR {rank} 0 7\n"
                               f"SPEC_PACKED {rank} 0 0 3 1 8 9 1 6 2 2\n")
            self.assertEqual(packed_trace(root), [(7, [(3, 1, 8, 9, 1, 6, 2, 2)])])
            original = log.read_text()
            for change in ("1 5 2 2", "1 6 2", "1 6 2 -1"):
                log.write_text(original.replace("1 6 2 2", change))
                with self.assertRaises(ValueError):
                    packed_trace(root)
            log.write_text(original)
            ops.write_bytes(b"other operations")
            with self.assertRaises(ValueError):
                packed_trace(root)

    def test_fixed_passes_check_schedule_separately_from_predictions(self):
        live = [Step(3, 0, 3, (1, 8, 9), (), (), (1, 2)),
                Step(1, 0, 1, (5, 4, 3), (), (), (3,))]
        full = [live[0], None, live[1]]
        source = (7, (1, 2, 3), full, live)
        self.assertEqual(packed_program(7, live), "7 3 2 1 8 9 2 1 1 5 4 3 3")
        records = [(3, 1, 8, 9, 2, 2, 2, 2), (1, 5, 4, 3, 1, 3, 1, 3)]
        self.assertEqual(verify_packed((7, records), source, full), (0, 0))
        records[0] = (3, 1, 8, 7, 1, 6, 2, 2)
        self.assertEqual(verify_packed((7, records), source, full), (1, 1))
        records[0] = (3, 1, 8, 7, 1, 6, 1, 6)
        with self.assertRaises(ValueError):
            verify_packed((7, records), source, full)

    def test_fixed_history_recomputes_the_schedule(self):
        # The alternate target disagrees everywhere, and the recorded
        # one-row policy would skip every proposal. Neither should decide
        # the simulated advance on this different token history.
        tokens = tuple(range(10))
        full = [Step(10-i, 0, 1, (i, i+1, i+2), (10.,)*3, (1.,)*3, (99,),
                     (-20.,)+(0.,)*9) for i in tokens]
        self.assertEqual(schedule(full, tokens, 4), [(0, 4, 3), (4, 4, 3), (8, 2, 1)])
        full[0] = replace(full[0], ids=(10, 1, 2))
        self.assertEqual(schedule(full, tokens, 4)[:2], [(0, 4, 0), (1, 4, 3)])
        with self.assertRaises(ValueError):
            schedule(full, tokens[:-1], 4)
        with self.assertRaises(ValueError):
            request({(0, 0): full[0]}, 0, True)

    def test_nvfp4_evidence_and_unchecked_bonus(self):
        line = "SPEC_POSITION 0 0 1 6 0 1 100 1 2 3 -0x1.4p+4 -0x1.4p+4 -0x1.4p+4 1 2 3 1 -1 -1 -1"
        scores = "SPEC_EVIDENCE 0 0 1 0 1 0 0 1 0 0 1 0 0"
        p = parse([scores, line], 0)[0, 1]
        self.assertEqual(p.evidence[1::3], (1., 1., 1.))
        initial = replace(p, evidence=(), selected=-1)
        # Zero rows beyond the pending token. Its bonus matched draft one.
        offset = .1*(1 - 1/(1+math.exp(20*.376 + .222 + 1.076)))
        final = replace(p, remaining=5, evidence=(offset, *p.evidence[1:]))
        check_forecasts([initial, p, final])
        with self.assertRaises(ValueError):
            check_forecasts([initial, p, p])
        with self.assertRaises(ValueError):
            check_forecasts([initial, replace(p, selected=3)])
        for invalid in ([scores], [scores, scores, line], [scores.replace(" 1 0 0", " inf 0 0"), line]):
            with self.assertRaises(ValueError):
                parse(invalid, 0)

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
        # At cursor one, the first proposal fails. Both following
        # predictions are censored. At cursor two only one can be tested.
        scored = [replace(p, confidence=(20.,)*3, gaps=(0.,)*3, evidence=(0.,)*10)
                  for p in full]
        scored[1] = replace(scored[1], ids=(8, 3, 4))
        count, _, error = prediction_errors([("synthetic", [], scored, tokens)])
        self.assertEqual(count, 2)
        self.assertAlmostEqual(error, .5, places=2)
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
