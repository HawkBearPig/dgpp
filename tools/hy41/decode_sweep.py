#!/usr/bin/env python3
"""Measure a fixed corpus across active widths on one 16-slot Hy4.1 server."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean
import sys
import time

from replay_report import signature


WIDTHS = (1, 2, 4, 8, 16)
METRIC = "lts__t_sectors_op_read_lookup_miss_realtime.sum"


def run(args):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import serve_load
    from timed_load import TimedLoad

    load = TimedLoad()
    phases = []
    offsets = [time.time_ns() - time.perf_counter_ns()]
    for width in reversed(WIDTHS) if args.reverse else WIDTHS:
        for first in range(0, 16, width):
            load.phase(args.host, args.port, "tencent/Hy4.1-flash", width, 48, False, first,
                       serve_load.CLASSES["code"], 0, "code ", phases)
            signature(phases[-1])
    offsets.append(time.time_ns() - time.perf_counter_ns())
    with args.output.open("x") as f:
        json.dump(dict(phases=phases, offsets_ns=offsets), f, indent=2)


def groups(report):
    """Check output identity across widths, independent of admission order."""
    phases = report["phases"]
    by_width = {w: [p for p in phases if p["concurrency"] == w] for w in WIDTHS}
    if len(phases) != sum(16 // w for w in WIDTHS):
        raise ValueError("expected a complete sweep")
    reference = None
    for width, burst in by_width.items():
        if len(burst) != 16 // width:
            raise ValueError(f"missing phases at width {width}")
        replies = []
        for p in burst:
            steps, tokens, _, _, batch = signature(p)
            ms = p["engine"]["step_ms"]
            if (steps < 1 or tokens != 47 * width or len(batch) != width
                    or any(row[2] != 48 for row in batch) or not math.isfinite(ms) or ms <= 0):
                raise ValueError(f"incomplete decode at width {width}")
            # Late admissions can put another prefill inside the PM span.
            # The isolated controls delivered their first updates within 2 ms.
            first = [r["first"] for r in p["requests"]]
            if (not all(map(math.isfinite, first)) or max(first) - min(first) > .010
                    or ("spec_decode" not in p["engine"] and steps != 47)):
                raise ValueError(f"staggered decode at width {width}")
            replies.extend(batch)
        if len({row[0] for row in replies}) != 16:
            raise ValueError("expected 16 distinct prompts")
        replies.sort()
        if reference is None:
            reference = replies
        if reference != replies:
            raise ValueError(f"response or prompt group changed at width {width}")
    return by_width


def windows(report):
    offsets = report["offsets_ns"]
    if len(offsets) != 2 or abs(offsets[0] - offsets[1]) > 1_000_000:
        raise ValueError("client clock shifted by over 1 ms")
    offset = round(mean(offsets))
    for p in report["phases"]:
        start = min(r["first"] for r in p["requests"])
        end = max(r["last"] for r in p["requests"])
        if end <= start:
            raise ValueError("empty decode interval")
        yield p["concurrency"], round(start * 1e9) + offset, round(end * 1e9) + offset


class BandwidthProfile:
    """Attribute the profiled read-time difference using elapsed time per rate band."""

    def __init__(self, stream_gbps):
        if not math.isfinite(stream_gbps) or stream_gbps <= 0:
            raise ValueError("expected a positive measured streaming rate")
        self.reference = stream_gbps
        self.elapsed = {w: [0] * 4 for w in WIDTHS}
        self.gap = {w: [0.] * 4 for w in WIDTHS}

    def account(self, width, ns, gbps):
        relative = gbps / self.reference
        band = (relative >= .5) + (relative >= .85) + (relative >= 1)
        self.elapsed[width][band] += ns
        # A sample above the reference contributes a negative difference.
        self.gap[width][band] += ns * (1 - relative)

    def report(self, steps_by_width, ranks):
        print(f"Profiled intervals vs {self.reference:g} GB/s. "
              "Bands are <50%, 50–85%, 85–100%, >=100%.")
        print("Rows      time in each band (%)      signed difference (ms/step)       total")
        for w, steps in steps_by_width.items():
            elapsed = self.elapsed[w]
            pct = [v * 100 / sum(elapsed) for v in elapsed]
            gaps = [v * 1e-6 / (steps * ranks) for v in self.gap[w]]
            print(f"{w:4} " + "".join(f"{v:7.2f}" for v in pct) + "  "
                  + "".join(f"{v:9.3f}" for v in gaps) + f"  {sum(gaps):9.3f}")


def counters(lines, intervals, profile=None):
    """Integrate 32-byte sectors over client update spans in timestamp order."""
    it = iter(intervals)
    current = next(it, None)
    volumes = {w: 0.0 for w in WIDTHS}
    prev = None
    covered = 0
    for line in lines:
        if not line or not line[0].isdigit():
            continue
        start, end, *fields = line.split()
        a, b = int(start), int(end)
        if b <= a or (prev is not None and prev > a + 2_000):
            raise ValueError("invalid counter ordering")
        values = dict(field.split("=", 1) for field in fields)
        sectors = float(values[METRIC])
        if not math.isfinite(sectors) or sectors < 0:
            raise ValueError("invalid sector count")
        while current and b > current[1]:
            width, lo, hi = current
            if a > max(lo, prev or 0) + 2_000:
                raise ValueError("gap in counter coverage")
            overlap = min(b, hi) - max(a, lo)
            covered += overlap
            gbps = sectors * 32 / (b - a)
            volumes[width] += gbps * overlap * 1e-9
            if profile is not None:
                profile.account(width, overlap, gbps)
            if b < hi:
                break
            if abs(covered / (hi - lo) - 1) > .001:
                raise ValueError("inconsistent counter coverage")
            covered = 0
            current = next(it, None)
        if not current:
            return volumes
        prev = b
    raise ValueError("missing counter coverage")


def compare(controls, profiled, files, stream_gbps=None):
    """Combine only equal decode shapes. A profiled burst may use different drafts."""
    if len(files) != 4 or len({p.resolve() for p in files}) != 4:
        raise ValueError("expected one counter file per GPU")
    normal = [groups(x) for x in controls]
    sampled = groups(profiled)
    intervals = list(windows(profiled))
    profile = BandwidthProfile(stream_gbps) if stream_gbps is not None else None
    volumes = []
    for path in files:
        with path.open() as f:
            volumes.append(counters(f, intervals, profile))
    print("Engine decode rates exclude prefill. PM GB/s uses L2 read misses over streamed updates.")
    print("Rows  tok/s   ms/step   PMtok/s   PMGB/s   GB/token   Matched   EstGB/s")
    for w, measured in sampled.items():
        shape = [signature(p) for p in measured]
        elapsed = []
        steps = 0
        matched = []
        for control in normal:
            ref = [signature(p) for p in control[w]]
            if [r[-1] for r in ref] != [r[-1] for r in shape]:
                raise ValueError("burst composition or reply changed between runs")
            elapsed.append(sum(p["engine"]["step_ms"] for p in control[w]))
            steps += sum(r[0] for r in ref)
            if ref == shape and all(a["engine"].get("spec_decode") == b["engine"].get("spec_decode")
                                    for a, b in zip(control[w], measured)):
                matched.append(elapsed[-1])
        tokens = sum(r[1] for r in shape)
        pm_ms = sum(p["engine"]["step_ms"] for p in measured)
        pm_s = sum(b - a for width, a, b in intervals if width == w) * 1e-9
        gb = mean(v[w] for v in volumes)
        estimate = f"{1000 * gb / mean(matched):.2f}" if matched else "n/a"
        print(f"{w:4} {1000*tokens/mean(elapsed):7.2f} {sum(elapsed)/steps:9.2f} "
              f"{1000*tokens/pm_ms:9.2f} {gb/pm_s:8.2f} {gb/tokens:10.4f} "
              f"{len(matched):9} {estimate:>9}")
    if profile is not None:
        steps = {w: sum(p["engine"]["decode_steps"] for p in phases)
                 for w, phases in sampled.items()}
        profile.report(steps, len(files))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collect = commands.add_parser("run", help="use a dedicated, idle 16-slot server")
    collect.add_argument("output", type=Path)
    collect.add_argument("--host", default="127.0.0.1")
    collect.add_argument("--port", default=18741, type=int)
    collect.add_argument("--reverse", action="store_true")
    report = commands.add_parser("report", help="put a counter run between two controls")
    report.add_argument("before", type=Path)
    report.add_argument("during", type=Path)
    report.add_argument("after", type=Path)
    report.add_argument("counters", type=Path, nargs=4)
    report.add_argument("--stream-gbps", type=float, help="measured per-GPU read rate for time bands")
    args = parser.parse_args()
    if args.command == "run":
        run(args)
    else:
        compare([json.loads(p.read_text()) for p in (args.before, args.after)],
                json.loads(args.during.read_text()), args.counters, args.stream_gbps)
