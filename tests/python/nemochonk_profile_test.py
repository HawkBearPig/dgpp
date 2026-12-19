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


if __name__ == "__main__":
    unittest.main()
