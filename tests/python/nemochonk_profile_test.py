#!/usr/bin/env python3
import sqlite3
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import nemochonk_profile as profile


class ProfileTest(unittest.TestCase):
    def test_overlapping_streams(self):
        k = profile.Kernel
        times = profile.intervals([
            k("bus_allreduce_flag_kernel", 0, 10, 1, 1),
            k("l2_prefetch_kernel", 1, 6, 1, 1),
            k("mma_gemv_kernel", 4, 8, 1, 1),
            k("bus_allreduce_flag_kernel", 5, 9, 1, 1),
            k("route_kernel", 11, 15, 1, 2),
        ])
        self.assertEqual(times, dict(span_ms=15e-6, gap_ms=1e-6, bus_alone_ms=3e-6,
                                     bus_prefetch_only_ms=3e-6, bus_compute_ms=4e-6))

    def test_expert_reuse_and_padding(self):
        means = profile.route_means([
            "rank 0 NemoChonk routes slots=8 rows=32 calls=36 experts=3600",
            "NemoChonk routes slots=8 rows=32 calls=72 experts=9000",
            "NemoChonk routes slots=0 rows=8 calls=3 experts=120",
        ])
        shape = profile.Shape(8, 32, (8, 8, 8), True, False)
        dense, routed = profile.weights(shape, means)
        self.assertIsNone(profile.weights(shape, {})[1])
        self.assertEqual(routed, (4200 + 120) * 2 * 1536 * 1792 * 17 / 32)
        self.assertLess(dense, profile.weights(shape._replace(input_gather=False), means)[0])
        self.assertGreater(dense, profile.weights(shape._replace(output_gather=True), means)[0])
        with self.assertRaises(ValueError):
            profile.route_means(["NemoChonk routes slots=1 rows=1 calls=1 experts=11"])

    def test_short_index_and_compact_chain(self):
        shape = profile.Shape(8, 24, (8, 8, 4), True, True)
        means = {(8, 24): 95, (0, 8): 45, (0, 4): 21}
        dense, routed = profile.weights(shape, means)
        short, same = profile.weights(shape, means, short_context=True)
        self.assertEqual(dense - short, 15 * 5632 * (1024 + 8) * 2)
        self.assertEqual(routed, same)
        self.assertEqual(routed, (36 * 95 + 2 * 45 + 21) * 2 * 1536 * 1792 * 17 / 32)

    def test_three_rank_padded_experts_and_uneven_draft(self):
        shape = profile.Shape(1, 4, (1, 1, 1), False, False)
        means = {(1, 4): 37, (0, 1): 10}
        first, expert = profile.weights(shape, means, True, 3)
        second, _ = profile.weights(shape, means, True, 3, 1)
        last, _ = profile.weights(shape, means, True, 3, 2)
        raw, _ = profile.weights(shape, means, True, 3, raw_tails=True)
        gathered = shape._replace(input_gather=True, output_gather=True, draft_gathers=(True,) * 3)
        full = 5632 * (512 * 2 + 2 * 1536 * 1.5)
        sliced = 2 * (5632 * (176 + 512) + 1536 * 1888)
        self.assertEqual(first - profile.weights(gathered, means, True, 3)[0], 39 * (full - sliced))
        drafts = shape._replace(draft_gathers=(True, True, True))
        self.assertEqual(first - profile.weights(drafts, means, True, 3)[0], 3 * (full - sliced))
        self.assertEqual(expert, (36 * 37 + 30) * 2 * 1536 * 2432 * 17 / 32)
        self.assertEqual(first - second, 3 * 5632 * 2816 * 1.5)
        vocab = 128 * 5632 * (1.5 + 3 / 4)
        zeros = (128 * (40 + 39 + 4) + 256 * 15) * 5632 * 1.5
        self.assertEqual(second - last, vocab + zeros)
        self.assertEqual(raw - first, (40 * 896 + 39 * 2432 + 4 * 7552) * 5632 / 2)
        self.assertEqual(profile.weights(shape, means, world=3)[0] - first, 15 * 5632 * 1032 * 2)
        with self.assertRaises(ValueError):
            profile.weights(shape, means, world=3, rank=3)
        with self.assertRaises(ValueError):
            profile.weights(shape, means, world=4, raw_tails=True)

    def test_replay_boundary(self):
        with sqlite3.connect(":memory:") as db:
            db.executescript("""
                CREATE TABLE StringIds(id, value);
                INSERT INTO StringIds VALUES(1, 'norm_kernel'), (2, 'conv_kernel'), (3, 'route_kernel');
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(correlationId, shortName, start, end, gridX, gridY, graphNodeId);
            """)
            for replay, rows in enumerate([28, 28, 30, 32]):
                seq = [(1, rows, 1)] + [(2, 55, 8)] * 40 + [(3, rows, 2)] * 36 + [(3, 8, 2)] * 3
                for i, (name, x, y) in enumerate(seq):
                    db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(?,?,?,?,?,?,?)",
                               (replay, name, i, i + 1, x, y, int(rows != 32)))
            rows = list(profile.summarize(db, {}, 230.0))
        self.assertEqual([(r["rows"], r["replays"], r["input_gather"], r["output_gather"]) for r in rows],
                         [(28, 2, True, True), (30, 1, True, False)])
        self.assertEqual(rows[0]["drafts"], (8, 8, 8))
        self.assertIsNone(rows[0]["read_fraction"])

    def test_compiled_gather_at_same_width(self):
        with sqlite3.connect(":memory:") as db:
            db.executescript("""
                CREATE TABLE StringIds(id, value);
                INSERT INTO StringIds VALUES(1, 'norm_kernel'), (2, 'conv_kernel'), (3, 'route_kernel'),
                    (4, 'write_kernel'), (5, 'void nemo::write_kernel<(bool)0, (int)5632, (int)4>()'),
                    (6, 'void nemo::write_kernel<true, 5632, 3>()');
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(
                    correlationId, shortName, start, end, gridX, gridY, graphNodeId, demangledName);
            """)
            for replay, gathered in enumerate([0, 36, 1]):
                seq = [(1, 32, 1, 1)] + [(2, 55, 8, 2)] * 40
                seq += [(3, 32, 2, 3)] * 36 + [(3, 8, 2, 3)] * 4
                seq += [(4, 1, 1, 5 + (i < gathered)) for i in range(92)]
                db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(?,?,?,?,?,?,?,?)",
                               ((replay, name, i, i + 1, x, y, 1, symbol)
                                for i, (name, x, y, symbol) in enumerate(seq)))
            rows = list(profile.summarize(db, {}, 230.0, world=3))
        self.assertEqual([(r["output_gather"], r["replays"]) for r in rows], [(False, 2), (True, 1)])
        self.assertEqual(rows[0]["drafts"], (8, 8, 8, 8))
        self.assertAlmostEqual(rows[0]["dense_gb"] - rows[1]["dense_gb"], 0.258342912)

    def test_eager_target_and_tail(self):
        with sqlite3.connect(":memory:") as db:
            db.executescript("""
                CREATE TABLE StringIds(id, value);
                INSERT INTO StringIds VALUES(1, 'embed_gather_kernel'), (2, 'recur_kernel'),
                    (3, 'transition_kernel'), (4, 'write_kernel');
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(shortName, start, end, gridX, gridY, graphNodeId);
            """)
            t = 0
            for width, graph, writes in [(128, None, 92), (128, None, 0), (4, 22, 92),
                                         (32, 0, 91), (1, 0, 92)]:
                names = [1] + [2] * 40 + [3 if width >= 128 else 4] * writes
                for name in names:
                    db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(?,?,?,?,?,?)",
                               (name, t, t + 4, width, 1, graph))
                    t += 5
            walks = list(profile.eager_walks(db))
        self.assertEqual([w["rows"] for w in walks], [128, 1])
        self.assertEqual(walks[-1]["start_ns"], t - 133 * 5)
        self.assertEqual(walks[0]["span_ms"], 664e-6)
        self.assertEqual(walks[0]["gap_ms"], 132e-6)


if __name__ == "__main__":
    unittest.main()
