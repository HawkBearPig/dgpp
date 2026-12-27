import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from replay_report import last_session

from spec_stream import EXPERT, ORDER, amounts, decode_trial
from spec_wire import occupancy, partition, reserved_bytes, wire_times


class AddressTests(unittest.TestCase):
    @staticmethod
    def fixture():
        times = [k for a in ORDER[2] for k in (a, 100 + a)]
        return times + [16, *range(16)] * 41

    def test_tail_only(self):
        with TemporaryDirectory() as d:
            p = Path(d)/"rank.log"
            tag = "INFO  model tencent/Hy4.1-flash"
            radix = "INFO  model RadixArk/Hy4.1-flash-NVFP4"
            for content, suffix in (("", ""), ("header", "header"), (tag+"abc"+tag+"def", "def"),
                                    (tag+"x"+radix+"y", "y"), (radix+"x"+tag+"z", "z")):
                p.write_text(content)
                self.assertEqual(last_session(p), suffix)

    def test_order_and_traffic(self):
        layers, times = decode_trial(self.fixture(), 2, ORDER[2])
        self.assertEqual(times, (100, 101, 102, 103))
        fixed = [0]*240
        fixed[216] = 139198464
        fixed[239] = 8
        routes = dict(enumerate(range(9, 210, 5)))
        entry = ((2, 2000, sum(fixed)-2000), fixed, routes, layers)
        static, dynamic = amounts(entry)
        self.assertEqual(sum(static[:217]), 139198464)
        self.assertEqual(sum(dynamic), 16*41*EXPERT)
        self.assertEqual(dynamic[209], 16*EXPERT)
        routes[1] = routes[0]
        with self.assertRaises(ValueError):
            amounts(entry)

    def test_trace_guards(self):
        data = self.fixture()
        for at, value in [(0, 0), (1, 0), (8, 33), (9, 512), (9, 1), (10, -1)]:
            bad = list(data)
            bad[at] = value
            with self.assertRaises(ValueError):
                decode_trial(bad, 2, ORDER[2])
        with self.assertRaises(ValueError):
            decode_trial(data[:-17], 2, ORDER[2])

    def test_overlap_and_accounting(self):
        wire = [i for j in range(239) for i in (j*10, j*10+4)]
        result = occupancy(2400, wire+[2, 18, 25, 30], 2)
        self.assertEqual(result, (2400, 21, 956, 6, 950, 1429, ()))
        with self.assertRaises(ValueError):
            occupancy(2400, wire+[2, 18], 1, True)
        with self.assertRaises(ValueError):
            occupancy(2400, wire+[4, 2500], 1)
        with self.assertRaises(ValueError):
            occupancy(2400, wire+[30, 40, 20, 50], 2)

    def test_disjoint_correction_strips(self):
        self.assertEqual(reserved_bytes(235, 7077888), 24*1024**2)
        self.assertEqual(reserved_bytes(33, 4608), 16384)
        with self.assertRaises(ValueError):
            reserved_bytes(237, 4608)

    def test_causal_deadline(self):
        wire = [v for j in range(239) for v in (10*j, 10*j+4)]
        route = list(range(1, 42))
        work = [v for j in route for v in (10*j-5, 10*j-1)]
        codes = [2*j for j in route]
        row = occupancy(2400, wire+work, 41, due=codes, routed=route)
        self.assertEqual(len(row[-1]), 41)
        for a, b in ((1, 9), (5, 12)):
            with self.assertRaises(ValueError):
                occupancy(2400, wire+[a, b]+work[2:], 41, due=codes, routed=route)
        with self.assertRaises(ValueError):
            occupancy(2400, wire+work, 41, due=[3, *codes[1:]], routed=route)

    def test_chain_edges(self):
        wire = [v for j in range(239) for v in (10*j, 10*j+4)]
        route = list(range(4, 45))
        work = [v for j in route for v in (10*j-5, 10*j-1)]

        def check(arm, first, rest=work):
            return occupancy(2400, wire+first+rest, 42, chain=arm, bins=[3]+route, routed=route)

        # Fixed reads may follow their own exchange only in the divided
        # control. Arm 3 has to wait for exchange 1 to finish at 14.
        check(1, [19, 32])
        check(2, [8, 29])
        check(3, [14, 29])
        for arm, first in ((2, [19, 32]), (3, [8, 29])):
            with self.assertRaises(ValueError):
                check(arm, first)
        for arm in (1, 2, 3):
            for bad in ([31, 38], [35, 41]):
                with self.assertRaises(ValueError):
                    check(arm, [14, 29], bad+work[2:])

    def test_budget_conservation(self):
        bins = list(range(8, 209, 5))
        bins[-1] += 2
        cuts = [(i*10, i*10+2) for i in bins]
        result = partition(2200, cuts, bins)
        self.assertEqual(result["Expert intervals"], 82)
        self.assertEqual(result["Seven exchanges"], 68)
        self.assertEqual(sum(result.values()), 2200)
        with self.assertRaises(ValueError):
            partition(20, cuts, bins)

    def test_four_complete_rotations(self):
        groups = (235, 83, 42, 1)
        lines = [f"WIRE_LAYOUT 0 {j} 123 192 40 512 235 83 42 1" for j in range(4)]
        for i in range(1, 5):
            lines.append(f"STREAM_TRIAL 0 {i} 0 0")
            for arm in ORDER[i-1]:
                ticks = [k for j in range(239+groups[arm]) for k in (2*j, 2*j+1)]
                lines.append(f"WIRE_TRIAL 0 {i} 0 {arm} 0 1000 " + " ".join(map(str, ticks)))
        _, trials = wire_times(lines, 0, 1)
        self.assertEqual(len(trials), 4)
        for bad in (lines[:-1], lines+[lines[-1]], lines[:-2]+lines[-2:][::-1]):
            with self.assertRaises(ValueError):
                wire_times(bad, 0, 1)


if __name__ == "__main__":
    unittest.main()
