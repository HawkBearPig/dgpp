"""Four independent clocks, known physical event times and no device access."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import unittest
from unittest.mock import patch

from spec_bounds import (MS, Arrival, Bound, Event, Skew, bounds, clusters, describe_clusters,
                         elapsed, events, matched_times, report)
from spec_skew import Difference
from test_spec_report import layout


def stamps(exchanges, origins=(2**58, 15, 2**60, 7), starts=(0, 0, 0, 0)):
    return [[offset + starts[r], *(offset + t for e in exchanges for t in e[r])]
            for r, offset in enumerate(origins)]


def bracketed(middle):
    return stamps([[(100, 110)] * 4, middle, [(300, 310)] * 4])


class BoundsTest(unittest.TestCase):
    def test_late_producer_and_early_exit(self):
        middle = [(200, 270)] * 4
        middle[2] = (260, 270)
        short = Bound(-10, 10)
        late = Bound(50, 70)
        self.assertEqual(bounds(bracketed(middle), 1, 2, 4), Skew(short, late, short, late))
        # Exactly the same local duration advantage, due to an early exit.
        middle[2] = (200, 210)
        self.assertEqual(bounds(bracketed(middle), 1, 2, 4),
                         Skew(short, short, Bound(-70, -50), short))

    def test_one_other_late_peer(self):
        middle = [(200, 270), (255, 270), (260, 270), (200, 270)]
        skew = bounds(bracketed(middle), 1, 2, 8)
        self.assertEqual(skew.entry, Bound(50, 70))
        self.assertEqual(skew.margin, Bound(-5, 15))

    def test_propagate_constraints_through_another_rank(self):
        # Rank 2 enters when rank 1 exits at node 0. Rank 1 enters when 0
        # exits at node 2. Together they raise the lower bound by 20 ticks.
        t = stamps([[(80, 120), (80, 100), (100, 120), (80, 120)],
                    [(250, 260), (200, 260), (250, 260), (200, 260)],
                    [(280, 300), (300, 320), (280, 320), (280, 320)]])
        self.assertEqual(bounds(t, 1, 0, 1).margin.low, 0)

    def test_exclude_target_and_vary_radius_and_clock_error(self):
        messages = []
        for node in range(17):
            t = 100 * node
            messages.append([(t, t + (40 if abs(node - 8) <= 4 else 10))] * 4)
        # Including the candidate would incorrectly fix every offset exactly.
        messages[8] = [(800, 800)] * 4
        rows = stamps(messages)
        self.assertEqual(bounds(rows, 8, 0, 4).entry, Bound(-40, 40))
        self.assertEqual(bounds(rows, 8, 0, 8).entry, Bound(-10, 10))
        self.assertEqual(bounds(rows, 8, 0, 8, slack_ns=2).entry, Bound(-14, 14))

    def test_reject_inconsistent_neighbors_and_candidate(self):
        rows = bracketed([(200, 210)] * 4)
        rows[2][1] += 30
        rows[2][2] += 30
        with self.assertRaisesRegex(ValueError, "neighboring clock constraints"):
            bounds(rows, 1, 0, 4)
        rows = bracketed([(200, 210), (230, 240), (200, 210), (200, 210)])
        with self.assertRaisesRegex(ValueError, "held-out"):
            bounds(rows, 1, 0, 4)
        for node, rank, radius, slack in ((-1, 0, 4, 0), (3, 0, 4, 0), (1, 4, 4, 0),
                                           (1, 0, 0, 0), (1, 0, 4, -1)):
            with self.assertRaises(ValueError):
                bounds(rows, node, rank, radius, slack)
        with self.assertRaises(ValueError):
            bounds(rows[:3], 1, 0, 4)
        rows[1][3] = rows[1][2] - 1
        with self.assertRaisesRegex(ValueError, "unordered"):
            bounds(rows, 1, 0, 4)

    def test_graph_resets_and_last_target(self):
        path = [((1, 4, layout(1, 4)), 60 + i, 61 + i) for i in range(5)]
        ranks = [{} for _ in range(4)]
        for i in (6, 7):
            messages = [[(100 * j, 100 * j + 10)] * 4 for j in range(239)]
            messages[0] = [(20, 90), (80, 90), (20, 90), (20, 90)]
            messages[215] = [(21500, 21590)] * 4
            messages[215][2] = (21580, 21590)
            # Verifier clocks would contradict the target if used as neighbors.
            messages[216][0] = (21670, 21680)
            origins = [i * (r + 1) * 100000 for r in range(4)]
            for r, ts in enumerate(stamps(messages, origins, starts=(0, 65, 0, 0))):
                ranks[r][i] = (None, ts + [ts[-1] + 1])
        rows = list(events(path, ranks, 4))
        self.assertEqual(len(rows), 432)
        self.assertEqual({e.cursor for e in rows}, {61, 62})
        for first, last in ((rows[0], rows[215]), (rows[216], rows[431])):
            self.assertEqual(first.node, 0)
            self.assertEqual(first.skew.anchor, Bound(55, 75))
            self.assertEqual(first.skew.entry, Bound(50, 70))
            self.assertEqual(last.node, 215)
            self.assertEqual(last.local.rank, 2)
            self.assertEqual(last.skew.margin, Bound(70, 90))


class ClusterTest(unittest.TestCase):
    def test_local_gaps_and_phase(self):
        path = [(None, i + 60, i + 61) for i in range(6)]
        ranks = [{} for _ in range(4)]
        origin = 20 * MS * 10**10
        for r, phase in ((0, 0), (2, 1)):
            for step in (1, 2):
                base = origin + ((step - 1) * 20 + phase) * MS
                times = [base + j * MS for j in (0, 1, 6, 7, 16, 17, 18, 19)]
                if step == 2:
                    times[5] += 1  # Split the cluster at 10 ms plus one nanosecond.
                ranks[r][6 + step] = (None, times)

        def event(step, node, rank=0, lead=50000):
            return Event(step + 60, node, "", Difference(rank, lead, 0, 0, 0), None)

        # The event on rank 2 must not join rank 0, even with similar clocks.
        rows = [event(2, 2), event(1, 0), event(2, 1), event(1, 1, 2),
                event(1, 2), event(1, 1), event(1, 3, lead=49999)]
        groups = clusters(rows, path, ranks)
        self.assertEqual([(g[0].rank, len(g)) for g in groups], [(0, 3), (0, 1), (2, 1)])
        self.assertEqual([a.step for a in groups[0]], [1, 1, 2])
        self.assertEqual(groups[0][-1].entry - groups[0][0].previous, 21 * MS)
        self.assertEqual(sum(a.in_phase() for g in groups for a in g), 3)
        self.assertFalse(Arrival(0, 1, 0, origin + 10 * MS).in_phase())
        self.assertTrue(Arrival(0, 1, 0, origin + 10 * MS - 1).in_phase())

    def test_full_elapsed_intervals_and_residual(self):
        # Starts have very different clock origins. The local intervals
        # include an arbitrary inter-graph gap absent from the end stamps.
        ranks = []
        for r in range(4):
            start = 2**58 * (r + 1)
            steps = {}
            for i in range(1, 6):
                steps[7 + i] = (None, [start, start + 5])
                start += 10 * i + r + 1
            ranks.append(steps)
        current = elapsed(ranks, 7)
        self.assertEqual(current, {1: 12.5, 2: 22.5, 3: 32.5, 4: 42.5})
        control = {1: 10, 2: 20, 3: 30, 4: 40}
        largest = [Arrival(0, 1, 1, 2), Arrival(0, 3, 8, 10)]
        self.assertEqual(list(matched_times(control, current, largest)), [
            ("Cluster", 3, 60, 67.5), ("Other", 1, 40, 42.5), ("Total", 4, 100, 110)])
        self.assertEqual(list(matched_times(control, current, [])), [
            ("Other", 4, 100, 110), ("Total", 4, 100, 110)])
        with self.assertRaises(ValueError):
            list(matched_times({1: 10}, current, largest))
        output = StringIO()
        with redirect_stdout(output):
            describe_clusters([largest], "baseline", control, current)
        self.assertIn("steps 1–3", output.getvalue())
        self.assertIn("Other", output.getvalue())

    def test_first_directory_remains_the_control(self):
        roots = [Path(n) for n in ("control", "slow", "repeat")]
        path = [(None, i, i + 1) for i in range(4)]

        def load(root, _):
            end = (roots.index(root) + 1) * MS
            return (root.name, path), [{5: (None, [0]), 6: (None, [end])} for _ in range(4)]

        with (patch("spec_bounds.phases", return_value=[None]),
              patch("spec_bounds.unprofiled", side_effect=load),
              patch("spec_bounds.same_scalar_work", return_value=True) as match,
              patch("spec_bounds.events", return_value=[]),
              patch("spec_bounds.describe_clusters") as display,
              redirect_stdout(StringIO())):
            report(roots, None, [50], [4, 8], 0, 0, True)
        self.assertEqual(display.call_count, 3)
        self.assertEqual(match.call_args.args[0], ("control", path))
        self.assertEqual(display.call_args.args[1:], ("control", {1: MS}, {1: 3 * MS}))
