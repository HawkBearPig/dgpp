#!/usr/bin/env python3
"""Compare matched native and counter-sampled bursts across the five exchanges."""

import argparse
from pathlib import Path
from statistics import mean

from phase_report import Counters, align_clock
from replay_report import last_session
from spec_calendar import burst_misses
from spec_counters import calibration, unprofiled
from spec_interval import SLIDING, identity, profile
from spec_report import phases, same_scalar_work
from spec_stream import load


def bands(ts, m):
    start, low, attention, stop = (ts[2*m+k] for k in (1, 5, 7, 10))
    return low-start, attention-low, stop-attention


def measure(root, reference, wire, counters, gbps, interior=False):
    if (not all(identity(p) for p in (root, wire)) or gbps <= 0 or len(counters) != 4
            or len({p.resolve() for p in counters}) != 4):
        raise ValueError("incomplete rank or counter data")
    ref, = phases(reference/"free1.json")
    expected, entries, _ = load(wire, reference, wire=True)
    free, ranks = unprofiled(root, ref)
    if not same_scalar_work(expected, free):
        raise ValueError("unmatched workload")
    n = len(entries)
    plain, sample = [], []
    for rank, steps in enumerate(ranks):
        lines = last_session(root/f"serve_r{rank}.log").splitlines()
        data = calibration(lines, rank, steps, n)
        with counters[rank].open() as f:
            pm = Counters(f)
        convert = align_clock(rank, 1, pm, data, n)
        burst_misses(pm, convert, steps, 2*n, n)
        sample.append(profile(SLIDING, pm, convert, steps, 2*n, n, full=not interior))
        indices = range(n+1, 2*n-2) if interior else range(n, 2*n)
        plain.extend(bands(steps[i][1], m) for i in indices for m in SLIDING)
    us = [mean(v)/1000 for v in zip(*plain)]
    sampled = list(map(mean, zip(*sample)))
    print(root.name, len(plain), "paired intervals. Gap uses free timing and sampled volume.")
    print("Band          Free us     PM us   Miss MB   Gap us     -5 us    +5 us   Gap ms/step")
    for j, tag in enumerate(("Opening", "Attention", "Closing", "Total")):
        group = range(3) if j == 3 else (j,)
        duration = sum(us[k] for k in group)
        pm_us = sum(sampled[k] for k in group)/1000
        mb = [sum(sampled[k+i] for k in group)/1e6 for i in (3, 6, 9)]
        gap = [duration - v*1000/gbps for v in mb]
        print(f"{tag:12}", *(f"{v:8.3f}" for v in (duration, pm_us, mb[0], *gap)),
              f"{gap[0]*len(SLIDING)/1000:10.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "reference", "wire"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--counters", type=Path, nargs=4, required=True)
    parser.add_argument("--gbps", type=float, required=True)
    parser.add_argument("--interior", action="store_true", help="omit first and last two steps")
    measure(**vars(parser.parse_args()))
