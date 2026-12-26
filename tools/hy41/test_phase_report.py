"""CPU controls for the calibrated TP4 phase trace."""

from collections import Counter
import unittest

from phase_report import BandwidthProfile, Counters, METRIC, labels, records


class PhaseTest(unittest.TestCase):
    def test_interpolation(self):
        c = Counters([f"1000 2000 {METRIC}=20", f"2000 4000 {METRIC}=100"])
        self.assertEqual(c.at(1500), 320)
        self.assertEqual(c.at(3000), 2240)
        self.assertEqual(c.at(4000), 3840)
        for t in (999, 4001):
            with self.assertRaises(ValueError):
                c.at(t)
        for line in (f"0 1000 {METRIC}=2", f"2000 3000 {METRIC}=2", f"1000 2000 {METRIC}=nan"):
            with self.assertRaises(ValueError):
                Counters([f"0 1000 {METRIC}=1", line])
        moved = Counters([f"0 10000 {METRIC}=1", f"10001 20000 {METRIC}=2"])
        self.assertEqual(moved.jitter, 1)
        self.assertEqual(moved.at(20000), 96)
        with self.assertRaisesRegex(ValueError, "excessive"):
            Counters([f"0 10000 {METRIC}=1", f"10100 20000 {METRIC}=2"])

    def test_calibration_requires_independent_pulses(self):
        pulses = []
        t = 400000
        for i in range(8):
            t += 300000 + 40000 * i
            pulses.extend((t, t + 300000))
            t += 300000
        # Epoch timestamps exceed the integer precision of a double.
        clock = 1700000000000000000
        actual = clock + 52500
        lines = []
        for t in range(0, pulses[-1] + 250000, 10000):
            busy = any(a <= t < b for a, b in zip(pulses[::2], pulses[1::2]))
            lines.append(f"{actual+t} {actual+t+10000} {METRIC}={70000 if busy else 0}")
        self.assertEqual(Counters(lines).align(pulses, clock), 52500)
        idle = [s.replace("=70000", "=0") for s in lines]
        with self.assertRaisesRegex(ValueError, "calibration failed"):
            Counters(idle).align(pulses, clock)

    def test_engram_and_first_dense_layer_are_separate(self):
        shape = [-1728, 3072, 3072]
        for layer in range(41):
            if layer in (0, 5, 12, 23):
                shape.extend((1536, -3072))
            shape.extend((-1600, 3072, -3072, 1536, -3072))
        shape.append(3068)
        bins = Counter(labels(shape))
        self.assertEqual(bins["Exchange"], 216)
        self.assertEqual(bins["Experts"], 41)
        self.assertEqual(bins["FFNOutput"], 41)
        self.assertEqual(bins["Other"], 9)
        shape[-4] = 7
        with self.assertRaises(ValueError):
            labels(shape)

    def test_detailed_buckets_partition_the_same_intervals(self):
        shape = [-1728, 3072, 3072]
        for layer in range(41):
            if layer in (1, 3, 5, 7):
                shape.extend((1536, -3072))
            shape.extend((-1728 if layer % 4 == 0 else -1600, 3072, -3072, 1536, -3072))
        shape.append(3068)
        base, split = labels(shape), labels(shape, detail=True)
        self.assertEqual(len(base), len(split))
        self.assertEqual(split[1:4], ["First", "Indexed", "AttnSum"])
        self.assertEqual(Counter(s for b, s in zip(base, split) if b == "Exchange"),
                         {"First": 1, "LowGather": 41, "AttnSum": 42, "InGather": 41,
                          "LatentSum": 41, "OutGather": 41, "OtherBus": 9})
        self.assertEqual(Counter(s for b, s in zip(base, split) if b == "Attention"),
                         {"Indexed": 12, "Sliding": 30})
        for b, s in zip(base, split):
            if b not in ("Exchange", "Attention"):
                self.assertEqual(b, s)

    def test_trace_order_and_owner(self):
        with self.assertRaisesRegex(ValueError, "out-of-order"):
            records(["PHASES 0 1 0 123 125 " + "124 123 " * 217], 0)
        with self.assertRaisesRegex(ValueError, "owner"):
            records(["CALIBRATE 1 1 0 12 15"], 0)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            records(["CALIBRATE 1 1 0 12 15"] * 2, 1)

    def test_partial_low_rate_samples(self):
        c = Counters([f"0 10000 {METRIC}=10", f"10000 20000 {METRIC}=70000",
                      f"20000 30000 {METRIC}=0"])
        profile = BandwidthProfile(234)
        below = c.distribution(1, 3000, 22000, profile)
        self.assertEqual(c.at(22000, below) - c.at(3000, below), 9000)
        self.assertEqual(profile.elapsed[1], [9000, 0, 10000, 0])
        with self.assertRaisesRegex(ValueError, "cover"):
            c.distribution(1, 0, 30001, profile)
        coarse = Counters([f"0 1000000 {METRIC}=1"])
        with self.assertRaisesRegex(ValueError, "fine counter"):
            coarse.distribution(1, 1000, 2000, profile)
