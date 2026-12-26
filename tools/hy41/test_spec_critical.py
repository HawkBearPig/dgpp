import unittest

from spec_critical import (ARMS, MESSAGES, doses, fit, forecast, gather_sites, markers,
                           native_deltas, predict, progress_hits, read_stage, tile_rows)


class CausalStudy(unittest.TestCase):
    def test_link_floor_uses_only_other_sites(self):
        stage = [[100, 200, 300, 400] for _ in range(4)]
        exits = [[110, 201, 325, 429] for _ in range(4)]
        self.assertEqual(fit(stage, exits, [1]), [[10]*4]*4)
        with self.assertRaises(ValueError):
            fit(stage, exits, range(4))

    def test_directional_clock_offsets_cancel(self):
        starts = [[10, 20, 31], [8, 27, 33], [9, 21, 30], [11, 25, 34]]
        ends = [[17, 36, 42], [19, 38, 47], [23, 37, 44], [13, 38, 43]]
        def run(drift):
            def moved(t):
                return [[v+d for v in row] for d, row in zip(drift, t)]
            s = moved(starts)
            return predict(s, fit(s, moved(ends), [1]), 1, [11, 0, 0, 0])
        self.assertEqual(run([0]*4), run([1000000, 200, 700000, 50000000]))

    def test_slack_then_blocking(self):
        stage = [[10], [17], [12], [13]]
        floors = [[0]*4]*4
        self.assertEqual(predict(stage, floors, 0, [6, 0, 0, 0]), [0]*4)
        self.assertEqual(predict(stage, floors, 0, [24, 0, 0, 0]), [17]*4)
        self.assertEqual(predict(stage, floors, 0, [6]*4), [6]*4)

    def test_all_rank_shift_survives_the_chain(self):
        stage = [[i*100000 + r*201 for i in range(MESSAGES)] for r in range(4)]
        ends = [[t+10000 for t in row] for row in stage]
        total, parts = forecast(stage, ends, range(1, 101, 2), 0, 3)
        self.assertEqual(total, 750000)
        self.assertEqual(list(parts.values()), [6000, 24000]*25)

    def test_control_and_rotation(self):
        for j in range(50):
            self.assertEqual(doses(j, 0, 1), (0,)*4)
            self.assertEqual([doses(j, i, 2).count(0) for i in range(4)], [3]*4)
            for r in range(4):
                self.assertEqual(sorted(doses(j, i, 2)[r] for i in range(8)), [0]*6+[6000, 24000])

    def test_stage_coverage(self):
        t = [1] + [x for m in range(MESSAGES) for x in (2*m+2, 2*m+3)] + [500]
        def parse(logs):
            return read_stage(logs, 1, {0: ((0, 2, 62, 65), t)}, 43, (2,), 0)
        line = "CRITICAL_STAGE 1 0 " + "1 0 1 0 1 1" + " 1 0"*(MESSAGES-3)
        self.assertEqual(parse([line])[0][0][2], 7)
        for bad in ([], [line, line], [line+" 0"], [line[:-1]+"7"],
                    [line.replace("1 0 1 0", "2 0 1 0")]):
            with self.assertRaises(ValueError):
                parse(bad)

    def test_adjacent_native_effect_with_drift(self):
        values = [35 + i/10 - (arm%2)*0.2 for i, arm in enumerate(ARMS[2:])]
        effects = native_deltas(values)
        self.assertEqual(len(effects), 8)
        self.assertAlmostEqual(sum(effects)/len(effects), .2)
        with self.assertRaises(ValueError):
            native_deltas(values[:-1])

    def test_attention_layout(self):
        sizes = [0]*MESSAGES
        sizes[:42] = [-1600]*30 + [-1728]*12
        for m in (218, 221, 224, 227, 230):
            sizes[m] = -4800
        self.assertEqual(gather_sites((1, 1, sizes))[0], tuple(range(42)))
        sizes[228] = -4800
        with self.assertRaises(ValueError):
            gather_sites((1, 1, sizes))

    def test_forced_fallback_rejects_any_hit(self):
        ranks = [{0: ((0, 1, 62, 63), [])}]
        entries = [(None, None, None, [tuple(range(16))]*41)]
        with self.assertRaises(ValueError):
            progress_hits([["CRITICAL_HIT 0 0" + " 192 191"*41]], ranks, 1, entries)
        with self.assertRaises(ValueError):
            progress_hits([[]], ranks, 1, entries)

    def test_marker_conflict(self):
        graphs = [(1, x) for x in (4, 1, 2, 3)]
        lines = [f"SPEC_CRITICAL 0 {i} {r} 1 0" for i, (_, r) in enumerate(graphs)]
        self.assertEqual(markers(lines, 0, graphs), (1, 0))
        for bad in (lines[1:], lines + lines, lines[:3]+[lines[3][:-1]+"1"]):
            with self.assertRaises(ValueError):
                markers(bad, 0, graphs)

    def test_native_requires_actual_dispatch_on_every_scalar_capture(self):
        graphs = [(1, x) for x in (4, 1, 2, 3)] + [(2, 4), (1, 4)]
        mode = [f"SPEC_CRITICAL 0 {i} {r} 6 1" for i, (_, r) in enumerate(graphs[:4])]
        captures = [f"SPEC_EARLY_DOWN 0 {i} {41 if s == 1 else 0}"
                    for i, (s, _) in enumerate(graphs)]
        self.assertEqual(markers(mode + captures, 0, graphs), (6, 1))
        for bad in ([], captures[:-1], captures + captures[:1],
                    ["SPEC_EARLY_DOWN 0 0 0"] + captures[1:],
                    captures[:4] + ["SPEC_EARLY_DOWN 0 4 41"] + captures[5:]):
            with self.assertRaises(ValueError):
                markers(mode + bad, 0, graphs)

    def test_tiles_have_one_owner_and_disjoint_costs(self):
        fields = "CRITICAL_TILE 0 0 0 2 1 2 14 7 12 14 30 46 47 53 17 20 23 45 50 51 66"
        def read(line):
            return tile_rows(line, [100, 101, 110, 170], 3, (7, 17), 1)
        out = read(fields)
        self.assertEqual(out["Total"], sum(out[k] for k in ("Input", "Gate", "Join", "Down", "Reduce")))
        self.assertEqual(out["Join"], 2)
        self.assertEqual(out["FirstReady"], 15)
        for bad in (fields+" 1", fields.replace("17 ", "18 "), fields.replace("51 ", "49 ")):
            with self.assertRaises(ValueError):
                read(bad)


if __name__ == "__main__":
    unittest.main()
