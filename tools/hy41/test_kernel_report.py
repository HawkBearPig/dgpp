"""CPU checks for kernel correlation and adaptive branch attribution."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from kernel_report import measure, records
from spec_report import ARMS, ATTENTION, replay_arms


class KernelTest(unittest.TestCase):
    def test_match_by_launch_and_original_node(self):
        # Activity buffers and even launches may arrive out of order.
        lines = ["KN 2 103 -1 16 4 128 gate", "KN 2 508 0 1 1 512 sum 103",
                 "KT 508 42 18 25", "KT 103 42 15 22", "KT 508 37 5 9",
                 "KT 103 37 3 7", "KT_COUNT 4"]
        steps = {i: ((2, 0, 15, 17), []) for i in range(2)}
        graph, times = records(lines, steps)
        self.assertEqual(graph[2][508][2], (103,))
        self.assertEqual(times[0][508], (5, 9))
        for old, new in (("KT_COUNT 4", "KT_COUNT 3"), ("KT 508 37", "KT 103 37"),
                         ("KT 508 37", "KT 901 37"), ("18 25", "25 18"),
                         ("15 22", "8 22"), ("sum 103", "sum 201")):
            with self.assertRaises(ValueError):
                records([s.replace(old, new) for s in lines], steps)

    def test_reader_can_overlap_consumer(self):
        times = {1: (20, 26), 2: (22, 32), 3: (28, 33), 4: (25, 40),
                 5: (34, 49), 6: (48, 54), 7: (25, 30), 8: (29, 31)}
        nodes = dict(Low=1, Gate=2, Value=3, OutputRead=4, Output=5, Reduction=6,
                     KVRead=7, Absorb=8)
        result = measure(nodes, times)
        self.assertEqual(result["LayerSpan"], 34)
        self.assertEqual(result["OutputStartDelta"], 9)
        self.assertEqual(result["GateLead"], -4)
        self.assertEqual(result["OutputLead"], -6)
        self.assertEqual(result["KVLead"], -1)

    def test_reduction_offsets_keep_overlapping_work(self):
        nodes = dict(Producer=0, Reduction=1, Consumer=2, Read1=3, Read2=4)
        times = [(10, 30), (32, 53), (36, 70), (31, 40), (41, 57), (58, 62)]
        result = measure(nodes, times)
        self.assertEqual(result["ReductionStart"], 2)
        self.assertEqual(result["ConsumerStart"], 6)
        self.assertEqual(result["Read2Start"], 11)
        self.assertEqual(result["ReadAfterSum"], 4)
        self.assertEqual(result["ReadLead"], -21)
        self.assertEqual(result["ConsumerAfterSum"], 17)
        self.assertEqual(measure(dict(nodes, Read3=5), times)["ReadLead"], -26)
        del nodes["Read2"]
        self.assertEqual(measure(nodes, times)["ReadLead"], -4)

    def test_experiment_markers_must_agree(self):
        graphs = {8: (1, 3, []), 9: (1, 2, []), 10: (2, 4, [])}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [root / f"serve_r{i}.log" for i in range(4)]
            for p in paths:
                p.write_text("")
            self.assertEqual(replay_arms(root, graphs), ARMS)
            for i, p in enumerate(paths):
                p.write_text(f"SPEC_ATTENTION {i} 8\nSPEC_ATTENTION {i} 9\n")
            self.assertEqual(replay_arms(root, graphs), ATTENTION)
            for bad in ("", "SPEC_ATTENTION 0 8\n", "SPEC_ATTENTION 0 10\n",
                        "SPEC_ATTENTION 1 8\nSPEC_ATTENTION 1 9\n"):
                paths[0].write_text(bad)
                with self.assertRaises(ValueError):
                    replay_arms(root, graphs)
