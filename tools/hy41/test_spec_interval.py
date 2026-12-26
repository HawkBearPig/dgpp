"""Numerical, schedule and timing checks for the real five-message prototype."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from spec_interval import (ARMS, ATTENTION, GROUPS, NAMES, OUTPUT, PAYLOAD, PIPE, PRIORITY, SPREAD,
                           SUBSTITUTE, audit_checks, identity, interactions, interval_ns, markers,
                           paired, profile, schedule)


class IntervalTest(unittest.TestCase):
    def test_process_checks(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            rows = [f"node-{i} 42 VmSwap: 0 kB {'c'*64}\n" for i in range(4)]
            (p/"ranks-boot.log").write_text("".join(rows))
            after = p/"ranks-final.log"
            after.write_text("".join(reversed(rows)))
            self.assertEqual(identity(p), "c"*64)
            for bad in ("".join(rows[1:]), "".join(rows).replace("42", "43"),
                        "".join(rows).replace("0 kB", "1 kB")):
                after.write_text(bad)
                with self.assertRaises(ValueError):
                    identity(p)

    def test_shapes_and_message_volume(self):
        graphs, lines = {}, []
        for g, rows in enumerate((4, 1, 2, 3)):
            sizes = [0]*100 + [rows*v for v in (1536, -3072, -1600, 3072, -3072)]
            graphs[g] = 1, rows, sizes
            count = 8 if rows >= 3 else 10
            lines.append(f"SPEC_INTERVAL 0 {g} {rows} 1 1 {count} 34996224 27152 100 {PAYLOAD}")
        self.assertEqual(markers(lines, 0, graphs)[:2], (1, (100,)))
        for broken in (lines[1:], lines+lines, [lines[0]+'0', *lines[1:]]):
            with self.assertRaises(ValueError):
                markers(broken, 0, graphs)
        graphs[2][2][102] = -1728*2
        with self.assertRaises(ValueError):
            markers(lines, 0, graphs)

    def test_numerical_and_routing_evidence(self):
        steps = {i: ((0, arm, 62, 65), ()) for i, arm in enumerate(ARMS[:6])}
        ids = [((1, 13), (0, 8, 11))]
        checks = [f"INTERVAL_CHECK 2 {i} {ARMS[i]} 0" for i in range(3, 6)]
        routes = [f"INTERVAL_ROUTE 2 {i} 2 1 13 3 0 8 11" for i in range(2, 6)]
        audit_checks(checks+routes, 2, steps, 1, ids)
        for bad in (checks[1:]+routes, checks+routes[1:], checks+routes+routes,
                    checks[:-1]+[checks[-1][:-1]+'1']+routes,
                    checks+routes[:-1]+[routes[-1][:-1]+'2']):
            with self.assertRaises(ValueError):
                audit_checks(bad, 2, steps, 1, ids)

    def test_markers_and_rotation(self):
        logs = [[f"INTERVAL_ORDER {r} {g}" for g in range(4)] for r in range(4)]
        self.assertEqual(schedule(logs), PRIORITY)
        self.assertEqual(schedule([[]]*4), NAMES)
        with self.assertRaises(ValueError):
            schedule([*logs[:3], []])
        self.assertEqual(paired({i: 3*a for i, a in enumerate(ARMS)}, 1, 3), [6]*4)

    def test_distinguish_restored_outputs_from_inference(self):
        def logs(kind):
            return [[f"INTERVAL_{kind} {r} {g}" for g in range(4)] for r in range(4)]
        pipe, saved = logs("PIPE"), logs("REPLAY")
        self.assertEqual(schedule(pipe), PIPE)
        self.assertEqual(schedule(saved), SUBSTITUTE)
        self.assertEqual(schedule(logs("GROUPS")), GROUPS)
        self.assertEqual(schedule(logs("ATTENTION")), ATTENTION)
        self.assertEqual(schedule(logs("SPREAD")), SPREAD)
        self.assertEqual(schedule(logs("OUTPUT")), OUTPUT)
        self.assertEqual(interactions({i: (340, 330, 320, 314)[a] for i, a in enumerate(ARMS)}),
                         [4]*4)
        with self.assertRaises(ValueError):
            schedule([a+b for a, b in zip(pipe, saved)])
        with self.assertRaises(ValueError):
            schedule([*saved[:3], pipe[3]])

    def test_accounting_and_counter_coverage(self):
        class Counts:
            @staticmethod
            def at(t):
                return 13*t
        ts = [i*i for i in range(480)]
        core, outer, *parts = interval_ns(ts, 100)
        self.assertEqual(core, ts[210]-ts[201])
        self.assertEqual(sum(parts), core)
        self.assertEqual(outer, ts[211]-ts[200])
        fields = profile((100,), Counts(), lambda t: t, {1: (None, ts)}, 0, 4)
        self.assertEqual(sum(fields[:3]), core)
        for i in (3, 6, 9):
            self.assertEqual(sum(fields[i:i+3]), core*13)
        bands = profile((100,), Counts(), lambda t: t, {0: (None, ts)}, 0, 1, full=True, reader=True)
        spans = tuple(ts[j+1]-ts[j] for j in (208, 209, 210))
        self.assertEqual(bands[:3], spans)
        self.assertEqual(bands[3:], tuple(v*13 for v in spans)*3)
