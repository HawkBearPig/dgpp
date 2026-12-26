import unittest

from spec_report import parse
from spec_staged import (ARMS, ORDER, check_markers, check_schedule, complete_ms, hybrid_markers,
                         pad_markers, pairs, read_blocks, read_clock, read_tail)
from test_spec_report import layout, step


class SpecStagedTest(unittest.TestCase):
    def test_padding_matches_grid_resources_on_all_arms(self):
        graphs = {0: (1, 2, []), 2: (1, 4, []), 4: (4, 4, [])}
        lines = [f"SPEC_STAGE_PAD 0 {g} {graphs[g][1]} {a} 157 128 "
                 f"{49024 if a & 2 else 0} {2 if a & 2 else 6} 49152 2"
                 for g in (0, 2) for a in range(4)]
        self.assertIsNone(pad_markers([], 0, graphs))
        self.assertEqual(pad_markers(lines, 0, graphs),
                         ((157, 128, 0, 6, 49152, 2), (157, 128, 49024, 2, 49152, 2)))
        for bad in (lines[:-1], lines + lines[:1], [s.replace("49024", "49023") for s in lines],
                    [s.replace("49024 2", "49024 3") for s in lines],
                    [s.replace("157", "158") if "49024" in s else s for s in lines]):
            with self.assertRaises(ValueError):
                pad_markers(bad, 0, graphs)

    def test_one_row_requires_marker_for_this_graph(self):
        header = "SPEC_SHAPE 0 1 1 1 " + " ".join(map(str, layout(1, 1)))
        mark = "SPEC_STAGED 0 1 1 41 82"
        record = step(end=63, arm=3)
        graphs, _ = parse([header, mark, record], 0)
        check_markers([mark], 0, graphs)
        self.assertTrue(check_markers([mark, "SPEC_STAGE_WAIT 0 1"], 0, graphs))
        self.assertFalse(hybrid_markers([mark], 0, graphs))
        self.assertTrue(hybrid_markers([mark, "SPEC_STAGE_HYBRID 0 1"], 0, graphs))
        with self.assertRaises(ValueError):
            hybrid_markers(["SPEC_STAGE_HYBRID 1 1"], 0, graphs)
        for bad in ([], [mark, mark], [mark[:-1] + "1"], [mark.replace("0 1", "1 1")]):
            with self.assertRaises(ValueError):
                parse([header, *bad, record], 0)
            with self.assertRaises(ValueError):
                check_markers(bad, 0, graphs)

    def test_phase_clocks_preserve_signed_placement(self):
        graphs = {1: (1, 4, [])}
        steps = {0: ((1, 3, 62, 63), [])}
        header = "SPEC_STAGE_CLOCK 0 1"
        record = "SPEC_STAGE_TIME 0 0 3 328 328000 656000 328000 328000 -656000 656000 328"
        samples = read_clock([header, record], 0, graphs, steps)
        self.assertEqual(samples[0], (-2., 1., 1., 2., 1., 2., 100.))
        for bad in ([header], [record], [header, record, record],
                    [header, record.replace("-656000", "0")]):
            with self.assertRaises(ValueError):
                read_clock(bad, 0, graphs, steps)
        tail = "SPEC_STAGE_TAIL 0 0 3 41 -123000 -41000 0 -41000 41000 41000 82000 41000 123000 41"
        self.assertIsNone(read_tail([], 0, steps, samples))
        self.assertEqual(read_tail([tail], 0, steps, samples)[0],
                         (-3., -1., 0., -1., 1., 1., 2., 1., 3., 100.))
        for bad in ([tail, tail], [tail.replace("123000 41", "123001 41")],
                    [tail.replace("-123000", "-41000")]):
            with self.assertRaises(ValueError):
                read_tail(bad, 0, steps, samples)

    def test_full_grid_counts_and_per_block_totals(self):
        steps = {87: ((1, 0, 64, 65), [])}
        graphs = {1: (1, 1, [])}
        lines = ["SPEC_STAGE_CLOCK 0 1",
                 "SPEC_STAGE_TIME 0 87 0 3936 3936 7872 3936 3936 -7872 7872 3936",
                 "SPEC_STAGE_TAIL 0 87 0 41 -82 -82 -41 -82 41 41 82 41 82 41"]
        lines += [f"SPEC_STAGE_BLOCK 0 1 0 {j} 41 -82 41 82 41 82 41 {41 if j == 0 else 0} 41"
                  for j in range(96)]
        samples = read_clock(lines, 0, graphs, steps)
        tails = read_tail(lines, 0, steps, samples)
        self.assertEqual(len(read_blocks(lines, 0, steps, 43, samples, tails)), 96)
        for bad in (lines[:-1], lines + lines[-1:],
                    lines[:-1] + [lines[-1].replace(" 82 41 0 41", " 82 40 0 41")]):
            with self.assertRaises(ValueError):
                read_blocks(bad, 0, steps, 43, samples, tails)

    def test_complete_balanced_replies_and_local_times(self):
        self.assertEqual({(a, b) for row in ORDER for a, b in zip(row, row[1:])},
                         {(a, b) for a in range(4) for b in range(4) if a != b})
        for j in range(4):
            self.assertEqual(sorted(row[j] for row in ORDER), list(range(4)))
        n = 43
        graphs = {1: (1, 1, layout(1, 1)), 2: (1, 2, layout(1, 2))}
        engine = dict(decode_steps=n, decode_tokens=85, decode_rows=n, spec_decode={},
                      prompt_tokens=9, prompt_tokens_computed=9)
        usage = dict(prompt_tokens=9, completion_tokens=86, prompt_tokens_details={"cached_tokens": 0})
        replies = [dict(concurrency=1, engine=engine,
                        requests=[dict(status=200, text="answer", prompt_sha256="q", usage=usage)])]
        replies *= len(ARMS)
        steps = {b*n+k: ((1 if k == n-1 else 2, arm, 9+2*k, 10+2*k if k == n-1 else 11+2*k), [])
                 for b, arm in enumerate(ARMS) for k in range(n)}
        path = check_schedule(graphs, steps, replies)
        ranks = [{i: (meta, range(rank * 10**13 + i * 1000, rank * 10**13 + i * 1000 + 480))
                  for i, (meta, _) in steps.items()} for rank in range(4)]
        self.assertEqual(complete_ms(ranks, 2, n), ((n-1) * 1000 + 479) / 1e6)
        matched = list(pairs(path, ranks))
        self.assertEqual(len(matched), 160)
        for rows, sweep, group in matched:
            self.assertEqual(rows, 2)
            for arm in ORDER[sweep]:
                self.assertEqual(group[arm], [.001] + [41 / 1e6] * 4)
        # A one-row tail must use its reply's arm too.
        steps[4*n-1] = ((1, 0, 93, 94), [])
        with self.assertRaises(ValueError):
            check_schedule(graphs, steps, replies)


if __name__ == "__main__":
    unittest.main()
