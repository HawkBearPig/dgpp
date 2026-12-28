"""Whole-pass replay accounting and optimistic bounds."""
import sys
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import glm_loop_system as system
    from glm_loop_predict import Pass, VISITS
    from glm_loop_profile import xylo_payload


def block(width, accepted):
    ids = np.tile(np.arange(width * 8).reshape(width, 8), (VISITS, 1, 1))
    return Pass(0, accepted, np.zeros(width - 1), ids, np.ones_like(ids))


@unittest.skipIf(np is None, "requires numpy")
class SystemTest(unittest.TestCase):
    def test_placements(self):
        p = block(2, 2)
        p.ids[:, 1] = p.ids[:, 0]
        for g in (1, 2, 4):
            self.assertEqual(system.placement(p.ids, g), sum(xylo_payload(p.ids)))
        p.ids *= 4
        self.assertEqual(system.placement(p.ids, 4), 4 * sum(xylo_payload(p.ids)))

    def test_phase_boundaries(self):
        names = ["spec_commit_kernel", "publish_drafts_kernel", "gate_rows", "blend_rows",
                 "gate_rows", "blend_rows"]
        batch = [(10*i, 10*i + (11 if name == "blend_rows" else 1), name, 1) for i, name in enumerate(names)]
        # The first blend can still be retiring when the next gate launches.
        np.testing.assert_array_equal(system.phases(batch, 60), [11, 9, 20, 10, 10])

    def test_target_collectives(self):
        def exchange(ns):
            return (0, ns, "bus_allreduce_flag_kernel", 1)
        batch = [exchange(5), (0, 1, "publish_drafts_kernel", 1), exchange(7)]
        batch += [exchange(1), exchange(2), exchange(3)] * 106 + [exchange(8)]
        np.testing.assert_array_equal(system.target_collectives(batch), [106, 212, 318])
        with self.assertRaises(ValueError):
            system.target_collectives(batch[:-1])

    def test_replay(self):
        n, t = system.replay([(block(2, 2), {"a": 20}), (block(4, 1), {"a": 30}),
                              (block(4, 3), {"a": 30})])
        self.assertEqual((n, t["trimmed"], t["oracle"], t["wall"]), (3, 2, 70, 80))
        self.assertEqual(t["committed"], 6)
        self.assertLess(t["useful"], t["rounded"])
        self.assertLess(t["rounded"], t["routed"])

    def test_leaf(self):
        self.assertIsNone(system.leaf_position([.8, .7, .6]))
        self.assertEqual(system.leaf_position([.8, .15, .1]), 2)
        self.assertEqual(system.leaf_position([.1]), 1)

    def test_policy(self):
        p = block(4, 2)
        times = {2: 10, 4: 20}
        self.assertEqual(system.narrower(p, [.9, .1, .9], times, 10), 2)
        self.assertEqual(system.narrower(p, [.9, .8, .7], times, 10), 4)
