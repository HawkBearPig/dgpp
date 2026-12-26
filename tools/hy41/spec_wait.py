#!/usr/bin/env python3
"""Check a full TP4 dependency replay with adaptive, depth-three DFly enabled."""

import argparse
import math
from pathlib import Path
from statistics import mean, median

from layer_report import WAITS, arm_statistics, mode, wait_effects
from replay_report import last_session, signature
from spec_report import phases, summary

REPEATS = 1 + 2 * len(WAITS)


def samples(lines, rank, nsteps=40):
    """Require the same target row count and cursor path in each sweep."""
    layouts, positions, times = set(), [], []
    for line in lines:
        if line.startswith("HY41_LAYER layout "):
            owner, rows, *dims = map(int, line.split()[2:])
            if (owner != rank or rows in layouts or not 1 <= rows <= 4 or
                    dims != [0, 0, 0, 1068288 * rows]):
                raise ValueError("unexpected target layer layout")
            layouts.add(rows)
        elif line.startswith("HY41_WAIT "):
            _, owner, width, index, arm, start, end, elapsed, errors, first, code = line.split()
            step = len(times)
            value = float(elapsed)
            rows, a, b = int(width), int(start), int(end)
            if (int(owner) != rank or int(index) != step or int(arm) != mode(step, nsteps, WAITS)
                    or rows not in layouts or not 1 <= b - a <= rows or a < 0
                    or not math.isfinite(value) or value <= 0
                    or (errors, first, code) != ("0", "-1", "0")):
                raise ValueError(f"failed or misordered delivery check in {line}")
            if step < nsteps:
                if step and a != positions[-1][2]:
                    raise ValueError("discontinuous cursor in recording")
                positions.append((rows, a, b))
            elif positions[step % nsteps] != (rows, a, b):
                raise ValueError("changed verification path")
            times.append(value)
    if layouts != {1, 2, 3, 4} or len(times) != REPEATS * nsteps:
        raise ValueError("missing scalar variants or incomplete sweeps")
    return positions, times


def check_workload(bursts, ref, positions):
    # The first request conditions the adaptive controller. Its depth choices
    # can differ from the recording and the two counterbalanced sweeps.
    nsteps = len(positions)
    if len(bursts) != REPEATS + 1 or not 25 <= nsteps <= 99:
        raise ValueError("expected conditioning, recording and two sweeps")
    summary(bursts)
    attempts = [sum(r > j for r, _, _ in positions) for j in (1, 2, 3)]
    accepts = [sum(b - a > j for _, a, b in positions) for j in (1, 2, 3)]
    for i, p in enumerate(bursts):
        e = p["engine"]
        if (signature(p)[3:] != signature(ref)[3:] or p["concurrency"] != 1 or len(p["requests"]) != 1
                or e["decode_tokens"] != 99 or e["decode_steps"] != nsteps or e["decode_rows"] != nsteps
                or positions[0][1] != e["prompt_tokens"]):
            raise ValueError("wrong prompt, response or request shape")
        if i and (e["spec_decode"]["attempts"] != attempts or
                  e["spec_decode"]["accepts"] != accepts):
            raise ValueError("depth or acceptance disagrees with recorded cursor path")


def report(root, reference):
    streams = [(root / f"serve_rank{rank}.ops").read_bytes() for rank in range(4)]
    if not streams[0] or len(set(streams)) != 1:
        raise ValueError("missing or different operation streams")
    bursts = phases(root / "repeated1.json")
    nsteps = bursts[0]["engine"]["decode_steps"] if bursts else 0
    if not 25 <= nsteps <= 99:
        raise ValueError("wrong scalar burst length")
    positions, ranks = None, []
    for rank in range(4):
        path, times = samples(last_session(root / f"serve_r{rank}.log").splitlines(), rank, nsteps)
        if positions is not None and path != positions:
            raise ValueError("ranks disagree on verification path")
        positions = path
        ranks.append(times)
    ref, = phases(reference)
    check_workload(bursts, ref, positions)
    n = (nsteps - 2) // len(WAITS) * len(WAITS)
    checks = len(ranks) * nsteps * 2 * (len(WAITS) - 1) * 216
    print(f"Matched {REPEATS + 1} cold replies and {checks} target deliveries.")
    print(f"Timing {n} positions in complete cycles. Full speculative graph in ms.")
    print("Mode                   Graph     Change    Median  Wins  Max rank spread")
    for arm, name in enumerate(WAITS):
        times, diff, _, spread = arm_statistics(ranks, nsteps, arm, WAITS)
        print(f"{name:<21} {mean(times):7.3f} {mean(diff):+10.3f} {median(diff):+9.3f}"
              f" {sum(d < 0 for d in diff):5d} {spread:16.3f}")
    print("Group       Order     Mean   Median  Wins   Sweep 1  Sweep 2")
    for row in wait_effects(ranks, nsteps):
        print("{:11} {:6} {:+7.3f} {:+8.3f} {:5} {:+9.3f} {:+8.3f}".format(*row))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("reference", type=Path, help="ordinary release cold free1.json")
    args = parser.parse_args()
    report(args.directory, args.reference)
