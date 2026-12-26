"""CPU-only tests for the constant-corpus diagnostic."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from decode_sweep import BandwidthProfile, METRIC, WIDTHS, compare, counters, groups, windows


def sweep():
    phases = []
    for width in WIDTHS:
        for start in range(0, 16, width):
            usage = dict(prompt_tokens_details=dict(cached_tokens=0), prompt_tokens=18,
                         completion_tokens=48)
            batch = [dict(prompt_sha256=str(j), usage=usage, status=200, text=str(j),
                          first=len(phases), last=len(phases) + .5)
                     for j in range(start, start + width)]
            engine = dict(prompt_tokens=18 * width, prompt_tokens_computed=18 * width,
                          step_ms=499, decode_rows=47 * width, decode_steps=47,
                          decode_tokens=47 * width)
            phases.append(dict(engine=engine, requests=batch, concurrency=width))
    return dict(offsets_ns=[0, 0], phases=phases)


class SweepTest(unittest.TestCase):
    def test_reordering_and_repeats(self):
        report = sweep()
        batch = report["phases"][-1]["requests"]
        batch.reverse()
        groups(report)
        batch[-1] = batch[0]
        with self.assertRaises(ValueError):
            groups(report)

    def test_cold_identity(self):
        report = sweep()
        report["phases"][2]["requests"][0]["text"] = "other"
        with self.assertRaises(ValueError):
            groups(report)
        report = sweep()
        report["phases"][2]["requests"][0]["usage"]["prompt_tokens_details"]["cached_tokens"] = 1
        with self.assertRaises(ValueError):
            groups(report)

    def test_coverage(self):
        ranges = [(1, 500000, 1500000)]
        lines = [f"0 1000000 {METRIC}=6", f"1000000 2000000 {METRIC}=8"]
        self.assertAlmostEqual(counters(lines, ranges)[1], 7 * 32e-9, places=12)
        for bad in (lines[:1], lines[1:], [lines[0], f"1300000 2000000 {METRIC}=8"]):
            with self.assertRaises(ValueError):
                counters(bad, ranges)
        with self.assertRaises(ValueError):
            list(windows(dict(offsets_ns=[0, 2000000])))

    def test_time_bands_clip_intervals_and_keep_overshoot(self):
        # Sample rates are 0, 50, 85, 100 and 120 GB/s. Only the last
        # half of the idle sample and first half of the overshoot count.
        profile = BandwidthProfile(100)
        lines = [f"{i * 3200} {(i + 1) * 3200} {METRIC}={rate * 100}"
                 for i, rate in enumerate((0, 50, 85, 100, 120))]
        volume = counters(lines, [(8, 1600, 14400)], profile)[8]
        self.assertEqual(profile.elapsed[8], [1600, 3200, 3200, 4800])
        self.assertAlmostEqual(profile.gap[8][3], -320)
        self.assertAlmostEqual(sum(profile.gap[8]), 12800 - volume * 1e9 / 100)
        for rate in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                BandwidthProfile(rate)

    def test_staggered_admission(self):
        report = sweep()
        report["phases"][-1]["requests"][-1]["first"] += .2
        with self.assertRaisesRegex(ValueError, "staggered decode"):
            groups(report)
        report = sweep()
        report["phases"][-1]["engine"]["decode_steps"] = 49
        with self.assertRaisesRegex(ValueError, "staggered decode"):
            groups(report)

    def test_unpaired_attempts(self):
        report = sweep()
        with TemporaryDirectory() as temp:
            files = [Path(temp) / str(i) for i in range(4)]
            for path in files:
                path.write_text(f"0 32000000000 {METRIC}=8000000000\n")
            report["phases"][-1]["engine"]["spec_decode"] = {"attempts": [1]}
            out = StringIO()
            with redirect_stdout(out):
                compare([sweep(), sweep()], report, files)
            self.assertEqual(out.getvalue().count("n/a"), 1)
