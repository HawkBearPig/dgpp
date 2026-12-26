#!/usr/bin/env python3
"""Price read boundaries, outgoing deadlines and lookahead in the TP4 wire replay."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean

from replay_report import last_session
from spec_interval import identity
from spec_regions import plan, replay_partition
from spec_report import same_scalar_work
from spec_stream import load
from spec_wire import wire_times


ARMS = ("Gated", "Divided", "Outgoing", "Next")


def analyze(root, release, wire):
    digest = identity(root)
    if not digest or not identity(wire):
        raise ValueError("need executable and zero-swap checks")
    actual, entries, local = load(root, release, wire=True)
    control, expected, _ = load(wire, release, wire=True)
    if not same_scalar_work(actual, control) or entries != expected:
        raise ValueError("different path, inventory or ordered route IDs")
    schedule, payload = plan(actual[1], entries)
    n = len(local)
    layouts = None
    # Keep rotations separate. Ranks on a single exchange are correlated.
    costs = [[Counter() for _ in ARMS] for _ in range(4)]
    for r in range(4):
        lines = last_session(root / f"serve_r{r}.log").splitlines()
        current, rows = wire_times(lines, r, n, chains=True)
        if layouts and current != layouts:
            raise ValueError("chain layouts disagree")
        layouts = current
        threads = layouts[0][3]
        resources = [tuple(map(int, line.split()[1:]))
                     for line in lines if line.startswith("WIRE_RESOURCES ")]
        if (sorted(resources) != [(r, g, threads, 122, 0, 0) for g in range(4)] or
                any(row[3:] != (threads, 83, 235, 235, 235) for row in layouts.values())):
            raise ValueError("unexpected reader or exchange resources")
        for i, arms in enumerate(rows):
            for arm, row in enumerate(arms):
                total, read, bus, both, only, idle, cuts = row
                cost = costs[i//n][arm]
                cost.update(replay_partition(schedule[i % n], cuts, total))
                cost.update(Total=total, Reader=read, Wire=bus, Concurrent=both,
                            WireOnly=only, Neither=idle)
    print(f"{root.name} {digest}, {n} steps, {threads} gather threads, "
          f"{4*4*4*n*239:,} deliveries. {sum(payload.values())/(n*1e9):.6f} GB per step.")
    print("Mean ms/step. The three effects add each restriction in turn.")
    print(f"{'Region':16}", *(f"{a:>8}" for a in ARMS), "   Split     Send    Limit")
    def report(key, values):
        print(f"{key:16}", *(f"{v:8.4f}" for v in values),
              *(f"{y-x:+8.4f}" for x, y in zip(values, values[1:])))
    report("Local", [mean(row[j] for row in local)/1e6 for j in range(4)])
    for key in costs[0][0]:
        values = [mean(s[j][key] for s in costs)/(4*n*1e6) for j in range(4)]
        report(key, values)
    for i, sweep in enumerate(costs):
        report(f"Rotation {i+1}", [c["Total"]/(4*n*1e6) for c in sweep])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("release", type=Path)
    parser.add_argument("--wire", required=True, type=Path)
    args = parser.parse_args()
    analyze(args.log, args.release, args.wire)
