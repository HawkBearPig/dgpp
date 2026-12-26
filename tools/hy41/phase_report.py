#!/usr/bin/env python3
"""Join Hy4.1 GPU exchange records to CUPTI read misses using independent calibration pulses."""

import argparse
from array import array
from bisect import bisect_right
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from decode_sweep import BandwidthProfile, METRIC
from replay_report import last_session, signature


STEPS = {1: 99, 8: 47}
MESSAGES = 217


class Counters:
    """A piecewise linear integral in bytes with integer nanosecond endpoints."""

    def __init__(self, lines):
        self.times = array("q")
        self.total = array("d", [0.])
        self.jitter = 0
        for line in lines:
            if not line or not line[0].isdigit():
                continue
            low, high, fields = line.split(maxsplit=2)
            a, b = int(low), int(high)
            if not self.times:
                self.times.append(a)
            # A PM clock adjustment can shift adjoining endpoints by a
            # fraction of a sample. Use the preceding end, keep every
            # measured sector and reject missing or duplicated samples.
            delta = abs(a - self.times[-1])
            if b <= a or delta > min(2000, (b - a) // 5):
                raise ValueError("non-contiguous counter intervals")
            self.jitter += delta
            values = dict(item.split("=", 1) for item in fields.split())
            sectors = float(values[METRIC])
            if not math.isfinite(sectors) or sectors < 0:
                raise ValueError("bad sector count")
            self.times.append(b)
            self.total.append(self.total[-1] + 32 * sectors)
        if not self.times:
            raise ValueError("empty counter file")
        if self.jitter * 1000 > self.times[-1] - self.times[0]:
            raise ValueError("excessive timestamp discontinuities")

    def at(self, t, integral=None):
        values = self.total if integral is None else integral
        if t == self.times[-1]:
            return values[-1]
        i = bisect_right(self.times, t) - 1
        if i < 0 or i + 1 == len(self.times):
            raise ValueError("counter data does not cover calibration and decode")
        part = (t - self.times[i]) / (self.times[i + 1] - self.times[i])
        return values[i] + part * (values[i + 1] - values[i])

    def align(self, pulses, guess):
        # The GPU reads 64 MiB eight times with increasing idle intervals.
        # Fit only on these pulses. Never use the model's own activity.
        pairs = list(zip(pulses[::2], pulses[1::2]))
        if (len(pulses) != 16 or not all(100000 < b - a < 2000000 for a, b in pairs)
                or any(y - x < 200000 for x, y in zip(pulses[1::2], pulses[2::2]))):
            raise ValueError("invalid calibration train")

        def contrast(delta):
            active = quiet = 0.
            for a, b in pairs:
                t = a + guess + delta
                value = self.at(t)
                active += (self.at(b + guess + delta) - value) / (b - a)
                quiet += (value - self.at(t - 200000)) / 200000
            return (active - quiet) / 8, active / 8, quiet / 8, delta

        _, busy, idle, delta = max(map(contrast, range(-200000, 200001, 250)))
        if abs(delta) >= 190000 or busy < 135 or idle > 40:
            raise ValueError(f"calibration failed with {busy:.1f} busy and {idle:.1f} idle GB/s")
        return delta

    def distribution(self, width, lo, hi, profile):
        # Clip partial samples at the ends. Reject coarse or interrupted captures.
        if not self.times[0] <= lo < hi <= self.times[-1]:
            raise ValueError("counter data does not cover the traced steps")
        below = array("q", [0]) * len(self.times)
        i = bisect_right(self.times, lo) - 1
        while i >= 0 and i + 1 < len(self.times) and self.times[i] < hi:
            a, b = self.times[i], self.times[i + 1]
            if b - a > 50000:
                raise ValueError("need a fine counter trace with intervals <=50 us")
            ns = min(b, hi) - max(a, lo)
            speed = (self.total[i + 1] - self.total[i]) / (b - a)
            profile.account(width, ns, speed)
            below[i + 1] = below[i] + (b - a if speed < profile.reference / 2 else 0)
            i += 1
        return below


def labels(shape, detail=False):
    """Partition by actual gather (negative) and reduction (positive) sizes."""
    if len(shape) != MESSAGES:
        raise ValueError("expected 216 model exchanges and sampling")
    low = (-1600, -1728)
    result = ["Start"]
    for i, size in enumerate(shape):
        result.append("Exchange" if i < 216 else "Sampler")
        if i >= 215:
            name = "Head" if i == 215 else "Sampler"
        elif size in low and shape[i + 1] == 3072:
            name = "Attention"
        elif shape[i + 1] in low:
            name = "LowQKV"
        elif i >= 1 and shape[i-1] in low and shape[i:i+2] == [3072, -3072]:
            name = "FFNInput"
        elif i >= 2 and shape[i-2] in low and shape[i-1:i+2] == [3072, -3072, 1536]:
            name = "Experts"
        elif i >= 3 and shape[i-3] in low and shape[i-2:i+2] == [3072, -3072, 1536, -3072]:
            name = "FFNOutput"
        else:
            name = "Other"
        result.append(name)
    counts = Counter(result)
    if not (counts["Attention"] == 42 and counts["LowQKV"] == counts["FFNInput"]
            == counts["Experts"] == counts["FFNOutput"] == 41):
        raise ValueError("unrecognized TP4 graph layout")
    if detail:
        # The intervals on either side of a collective distinguish
        # identically sized messages (e.g. an Engram and a latent sum).
        after = {"Attention": "AttnSum", "FFNInput": "InGather",
                 "Experts": "LatentSum", "FFNOutput": "OutGather"}
        for i in range(MESSAGES - 1):
            j = 2 * i + 1
            if result[j+1] == "Attention":
                result[j] = "First" if not i else "LowGather"
            else:
                result[j] = after.get(result[j-1], "OtherBus")
        # A token key contributes 128 more channels at indexed layers.
        for i, size in enumerate(shape):
            j = 2 * i + 2
            if result[j] == "Attention":
                result[j] = "Indexed" if size == -1728 else "Sliding"
    return result + ["Between"]


def records(lines, rank):
    data = defaultdict(dict)
    shapes = defaultdict(list)
    for line in lines:
        if not line.startswith(("TRAFFIC ", "CALIBRATE ", "PHASES ", "PULSES ")):
            continue
        kind, *values = line.split()
        owner, w, index, *times = map(int, values)
        if owner != rank or w not in STEPS:
            raise ValueError("unexpected graph owner or row count")
        if kind == "TRAFFIC":
            if index != MESSAGES or len(times) != index:
                raise ValueError("unexpected bus count")
            shapes[w].append(times)
            continue
        if index in data[w, kind]:
            raise ValueError("duplicate trace record")
        if kind == "PHASES":
            times = [times[0], *times[2:], times[1]]
            if len(times) != 2 * MESSAGES + 2 or any(x > y for x, y in zip(times, times[1:])):
                raise ValueError("missing or out-of-order GPU timestamps")
        data[w, kind][index] = times
    for w, n in STEPS.items():
        if (len(shapes[w]) != 2 or shapes[w][0] != shapes[w][1]
                or set(data[w, "PHASES"]) != set(range(2 * n))
                or set(data[w, "PULSES"]) != {0, n - 1, n, 2 * n - 1}
                or set(data[w, "CALIBRATE"]) != {0, n}):
            raise ValueError("expected both parities and exactly two full bursts per width")
    return data, {w: rows[0] for w, rows in shapes.items()}


def account(rank, w, counters, data, shape, profile, detail=False):
    n = STEPS[w]
    names = labels(shape, detail)
    return integrate(rank, w, counters, data, n, [names] * n, profile)


def align_clock(rank, w, counters, data, n):
    """Interpolate the PM clock offset between the calibration trains."""
    rows = data[w, "PHASES"]
    lower, upper = data[w, "CALIBRATE"][n]
    if not 0 <= upper - lower < 100000:
        raise ValueError("failed to bracket the wall clock")
    guess = (lower + upper) // 2
    left, right = (data[w, "PULSES"][i] for i in (n, 2 * n - 1))
    before, after = (counters.align(p, guess) for p in (left, right))
    if abs(before - after) > 100000 or not left[-1] < rows[n][0] < rows[2*n-1][-1] < right[0]:
        raise ValueError("unstable alignment or calibration inside measured work")
    print(f"Rank {rank} rows {w} pulse offsets {before / 1000:.2f} to {after / 1000:.2f} us")

    def convert(t):
        drift = round((t - left[-1]) * (after - before) / (right[0] - left[-1]))
        return t + guess + before + drift

    return convert


def integrate(rank, w, counters, data, n, layouts, profile, *, convert=None):
    """Pair intervals at matching positions, allowing the graph to change every step."""
    rows = data[w, "PHASES"]
    if convert is None:
        convert = align_clock(rank, w, counters, data, n)
    # Exclude both edge launches. A complete step includes the interval
    # to the next entry. There are n-3 such pairs of interior launches.
    below = counters.distribution(w, convert(rows[n+1][0]), convert(rows[2*n-2][0]), profile)
    result = defaultdict(lambda: [0.] * 6)
    for i in range(1, n - 2):
        plain = rows[i] + [rows[i+1][0]]
        pm = rows[n+i] + [rows[n+i+1][0]]
        if plain[-1] <= plain[-2] or pm[-1] <= pm[-2]:
            raise ValueError("overlapping graph launches")
        ticks = list(map(convert, pm))
        volumes = [[counters.at(t + shift) for t in ticks] for shift in (0, -5000, 5000)]
        slow = [counters.at(t, below) for t in ticks]
        if len(layouts[i]) + 1 != len(plain) or len(pm) != len(plain):
            raise ValueError("counter layout and timestamps disagree")
        for j, name in enumerate(layouts[i]):
            cell = result[name]
            cell[0] += plain[j+1] - plain[j]
            cell[1] += pm[j+1] - pm[j]
            for k, values in enumerate(volumes):
                cell[k+2] += values[j+1] - values[j]
            cell[5] += slow[j+1] - slow[j]
    result["Total"] = list(map(sum, zip(*result.values())))
    return {k: [x / (n-3) for x in cells] for k, cells in result.items()}


def check_run(root, rank_files):
    hashes = set()
    for rank in range(4):
        ops = (root / f"serve_rank{rank}.ops").read_bytes()
        if not ops:
            raise ValueError("empty operation stream")
        hashes.add(hashlib.sha256(ops).digest())
    if len(hashes) != 1 or len({p.resolve() for p in rank_files}) != 4:
        raise ValueError("rank operations differ or counter inputs are repeated")
    for w, steps in STEPS.items():
        plain, pm = [json.loads((root / f"{name}{w}.json").read_text())["phases"]
                     for name in ("free", "pm")]
        if len(plain) != 1 or len(pm) != 1:
            raise ValueError("expected one cold burst per file")
        a, b = signature(plain[0]), signature(pm[0])
        if a != b or a[:3] != (steps, steps*w, steps*w) or len(a[-1]) != w:
            raise ValueError("control and counter bursts must match exactly")


def compare(root, rank_files, rate, detail=False):
    check_run(root, rank_files)
    profile = BandwidthProfile(rate)
    ranks = defaultdict(list)
    layout = None
    for rank, path in enumerate(rank_files):
        log = last_session(root / f"serve_r{rank}.log")
        data, shapes = records(log.splitlines(), rank)
        if layout is not None and shapes != layout:
            raise ValueError("rank exchange shapes differ")
        layout = shapes
        with path.open() as f:
            counters = Counters(f)
        print(f"Rank {rank} total absolute counter timestamp adjustment {counters.jitter} ns")
        for w, shape in shapes.items():
            ranks[w].append(account(rank, w, counters, data, shape, profile, detail))
        del counters

    print_intervals(ranks, rate)
    profile.report({w: n-3 for w, n in STEPS.items()}, len(rank_files))


def print_intervals(ranks, rate, unit="Rows"):
    print("Plain and PM are unprofiled and profiled ms per step. GB is profiled read misses per GPU.")
    print("EstGap subtracts GB / streaming rate from plain time. Shift columns move "
          "all boundaries by -5 and +5 us.")
    print("Low_ms is profiled time below half the reference read rate.")
    print(f"{unit} Interval    Plain_ms    PM_ms      GB    PMGB/s  EstGap_ms   GB(-5)   GB(+5)  Low_ms")
    for w, results in ranks.items():
        for name in results[0]:
            x, y, g, lo, hi, low = [mean(v) for v in zip(*(r[name] for r in results))]
            print(f"{w:4} {name:10} {x/1e6:8.3f} {y/1e6:8.3f} {g/1e9:7.4f} {g/y:8.2f}"
                  f" {(x-g/rate)/1e6:10.3f} {lo/1e9:8.4f} {hi/1e9:8.4f} {low/1e6:7.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, help="cluster log directory including cold burst JSONs")
    parser.add_argument("counters", type=Path, nargs=4, help="PM samples in rank order")
    parser.add_argument("--stream-gbps", type=float, required=True, help="measured per-GPU read rate")
    parser.add_argument("--detail", action="store_true",
                        help="split the exchanges by role and attention by layer type")
    args = parser.parse_args()
    compare(args.log, args.counters, args.stream_gbps, args.detail)
