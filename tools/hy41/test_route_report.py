import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import route_report as route


class RouteReportTest(unittest.TestCase):
    @staticmethod
    def assignments(rows):
        # Cycle between all-shared, partially shared and disjoint routes.
        result = {}
        for pos in range(route.WIDTH_STEPS[rows]):
            for layer in range(route.LAYERS):
                stride = (pos + layer) % 3 * 8
                result[pos, layer] = tuple(
                    (pos + layer + row * stride + slot) % route.EXPERTS
                    for row in range(rows) for slot in range(route.TOP_K))
        return result

    def records(self, rows=1, tables=None):
        steps = route.WIDTH_STEPS[rows]
        marker = "HY41_ROUTE" if rows == 1 else f"HY41_ROUTE{rows}"
        for _ in range(2):
            yield f"{marker} layout 2 41 217 1769472"
        tags = [route.route_tag(tables, p) if tables else p + 101 for p in range(steps)]
        for i in range(steps * route.REPEATS):
            pos, arm = i % steps, route.mode(i, rows)
            ids = tags[pos] if arm else 0
            marks = "200000 -100000 200000 200000 41 41" if arm else "0 0 0 0 0 0"
            yield (f"{marker} sample 2 {i} {arm} {25 + arm} {pos+1} {ids}"
                   f" 500000 8500000 {marks}")
        if tables:
            for (pos, layer), ids in tables.items():
                yield f"HY41_ROUTE_TABLE 2 {rows} {pos} {layer} " + " ".join(map(str, ids))

    def test_counterbalance(self):
        n = len(route.MODES)
        for rows, paired in ((1, 96), (2, 40), (3, 40), (4, 40)):
            steps = route.WIDTH_STEPS[rows]
            data = route.samples(self.records(rows), 2, rows)
            self.assertEqual(len(route.positions(rows)), paired)
            for p in range(steps):
                order = [route.mode(i, rows) for i in range(p, len(data), steps)]
                self.assertEqual(order[:n], order[n:][::-1])
                self.assertEqual(sorted(order[:n]), list(range(n)))
                for a in range(n):
                    self.assertEqual([data[i].ms for i in route.indices(p, a, rows)], [25 + a] * 2)
            for a in range(n):
                for start in (0, n):
                    before = [route.mode(r * steps + p - 1, rows)
                              for r in range(start, start + n) for p in route.positions(rows)
                              if route.mode(r * steps + p, rows) == a]
                    self.assertEqual(sorted(before), sorted(list(range(n)) * (paired // n)))

    @patch("layer_report.collect")
    def test_collection_widths(self, stagger):
        root = Path("test")
        route.collect(root, "local", 123)
        stagger.assert_called_once_with(root, "local", 123, widths={1: 99, 2: 47, 3: 47, 4: 47}, repeats=16)
        self.assertEqual(list(stagger.call_args.kwargs["widths"]), [1, 2, 3, 4])
        stagger.reset_mock()
        route.collect(root, "local", 123, 4)
        stagger.assert_called_once_with(root, "local", 123, widths={4: 47}, repeats=16)

    def test_repeated_experts_and_row_order(self):
        expected = self.assignments(4)
        lines = list(self.records()) + list(self.records(4, expected))
        legacy = route.samples(lines, 2)
        route.check_positions([legacy] * 4, 1, [route.route_tables(lines, 2)] * 4)
        records = route.samples(lines, 2, 4)
        tables = route.route_tables(lines, 2, 4)
        self.assertEqual(tables, expected)
        self.assertEqual({len(set(t)) for t in tables.values()}, {16, 40, 64})
        route.check_positions([records] * 4, 4, [tables] * 4)
        self.assertEqual(route.changes([records] * 4, 7, 1, 4)[0], [6] * 40)
        # Same active experts and counts, different physical row order.
        changed = tables.copy()
        ids = tables[1, 0]
        changed[1, 0] = ids[16:] + ids[:16]
        for ranks in ([tables] * 3 + [changed], [changed] * 4, []):
            with self.assertRaises(ValueError):
                route.check_positions([records] * 4, 4, ranks)

    def test_invalid_tables(self):
        lines = list(self.records(4, self.assignments(4)))
        last = lines.pop().split()
        for bad in ([], [" ".join(last)] * 2, [" ".join(last[:-1])],
                    [" ".join(last[:-1] + ["512"])], [" ".join(last[:-1] + [last[-2]])]):
            with self.assertRaises(ValueError):
                route.route_tables(lines + bad, 2, 4)

    def test_outlier_and_mismatch(self):
        rows = route.samples(self.records(), 2)
        ranks = [rows.copy() for _ in range(4)]
        i = route.indices(5, 0)[1]
        ranks[3][i] = rows[i]._replace(ms=57)
        diffs, sweeps, medians, spread = route.changes(ranks, 0, 1)
        self.assertEqual(len(diffs), 96)
        self.assertEqual(diffs[4], 3)
        self.assertEqual(medians, [-1] * 4)
        self.assertEqual(spread, 32)
        self.assertEqual(sweeps[0], -1)
        self.assertAlmostEqual(sweeps[1], -1 + 8 / len(diffs))
        for key in ("state", "routes"):
            i = route.indices(5, 2)[0]
            ranks[3][i] = rows[i]._replace(**{key: 909})
            with self.assertRaises(ValueError):
                route.check_positions(ranks)
            ranks[3][i] = rows[i]

    def test_invalid_trace(self):
        lines = list(self.records())
        for i, old, new in ((0, "217", "216"), (2, "25", "nan"), (3, "41 41", "40 41"),
                            (3, "-100000", "-200000"), (2, "0 0 25", "0 1 25")):
            bad = lines.copy()
            bad[i] = bad[i].replace(old, new)
            with self.assertRaises(ValueError):
                route.samples(bad, 2)
        with self.assertRaises(ValueError):
            route.samples(lines[:-1], 2)
        with self.assertRaises(ValueError):
            route.samples(lines, 3)

    def test_reference_and_rank_checks(self):
        engine = dict(decode_steps=99, decode_tokens=99, decode_rows=99,
                      prompt_tokens=21, prompt_tokens_computed=21)
        usage = dict(prompt_tokens=21, completion_tokens=100, prompt_tokens_details={"cached_tokens": 0})
        request = dict(status=200, prompt_sha256="input", text="output", usage=usage)
        phase = dict(engine=engine, requests=[request])
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for r in range(4):
                (root / f"serve_rank{r}.ops").write_text("same")
            ref = root / "free1.json"
            ref.write_text(json.dumps({"phases": [phase]}))
            repeated = root / "repeated1.json"
            repeated.write_text(json.dumps({"phases": [phase] * route.REPEATS}))
            route.verify_inputs(root, ref)
            (root / "serve_rank1.ops").write_text("different")
            with self.assertRaises(ValueError):
                route.verify_inputs(root, ref)
            (root / "serve_rank1.ops").write_text("same")
            request["text"] = "changed"
            repeated.write_text(json.dumps({"phases": [phase] * route.REPEATS}))
            with self.assertRaises(ValueError):
                route.verify_inputs(root, ref)

    def test_four_client_reference(self):
        engine = dict(decode_steps=47, decode_tokens=188, decode_rows=188,
                      prompt_tokens=84, prompt_tokens_computed=84)
        usage = dict(prompt_tokens=21, completion_tokens=48, prompt_tokens_details={"cached_tokens": 0})
        requests = [dict(status=200, prompt_sha256=str(i), text=str(i), usage=usage) for i in range(4)]
        phase = dict(engine=engine, requests=requests)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for r in range(4):
                (root / f"serve_rank{r}.ops").write_text("same")
            (root / "free4.json").write_text(json.dumps({"phases": [phase]}))
            repeated = root / "repeated4.json"
            repeated.write_text(json.dumps({"phases": [phase] * route.REPEATS}))
            route.verify_inputs(root, root, 4)
            requests.reverse()
            repeated.write_text(json.dumps({"phases": [phase] * route.REPEATS}))
            with self.assertRaises(ValueError):
                route.verify_inputs(root, root, 4)
