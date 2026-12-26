#!/usr/bin/env python3
"""Isolate the cost of reserving the expanded weight tile with no additional instructions."""

import argparse
from pathlib import Path
from statistics import mean

from replay_report import last_session
from spec_report import phases, report
from spec_staged import check_markers, check_schedule, describe, pairs

NAMES = ("Original", "ReserveHalf", "ReserveFull", "Staged")


def resources(lines, rank, graphs):
    records = {}
    for line in lines:
        if not line.startswith("SPEC_RESIDENCE "):
            continue
        owner, graph, rows, arm, sms, grid, block, regs, static, extra, limit = map(int, line.split()[1:])
        if (owner != rank or graph not in graphs or graphs[graph][:2] != (1, rows)
                or (graph, arm) in records or (grid, block) != (96, 64)
                or min(sms, limit, regs, static) <= 0 or extra < 0):
            raise ValueError("invalid launch resources")
        records[graph, arm] = (sms, grid, block, regs, static, extra, limit)
    expected = {(g, i) for g, (slots, _, _) in graphs.items() if slots == 1 for i in range(4)}
    if not records or set(records) != expected:
        raise ValueError("missing occupancy controls")
    values = []
    for arm in range(4):
        implementations = {rec for (_, a), rec in records.items() if a == arm}
        if len(implementations) != 1:
            raise ValueError("resource use varies with width")
        values.append(implementations.pop())
    original, half, full, staged = values
    if (original[:5] != half[:5] or original[:5] != full[:5] or original[5] or staged[5]
            or original[:3] != staged[:3] or sum(half[4:6])*2 != staged[4]
            or sum(full[4:6]) != staged[4] or original[-1] < half[-1] or half[-1] < full[-1]
            or full[-1] != staged[-1]):
        raise ValueError("the padded control failed to match the staged footprint")
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    graphs, ranks = report(args.root, args.reference, ["series.json"], True, check_only=True)
    previous = None
    for rank in range(4):
        lines = last_session(args.root / f"serve_r{rank}.log").splitlines()
        if check_markers(lines, rank, graphs):
            raise ValueError("expected the normal early launch")
        current = resources(lines, rank, graphs)
        if previous is not None and current != previous:
            raise ValueError("different launch resources on peers")
        previous = current
    replies = phases(args.root / "series.json")
    path = check_schedule(graphs, ranks[0], replies)
    print("Arm SMs grid block registers static_B dynamic_B active_blocks_per_SM")
    for name, resource in zip(NAMES, previous):
        print(name, *resource)
    describe(path, ranks, replies, names=NAMES)
    data = list(pairs(path, ranks))
    print("Added time, microseconds per layer. Full step, reduction, projection, both.")
    for a, b in [(0, 1), (0, 2), (2, 3), (0, 3)]:
        whole, reduction, projection = [mean(g[b][j]-g[a][j] for _, _, g in data)*1000/41
                                        for j in (0, 2, 3)]
        print(NAMES[a], "to", NAMES[b], *(f"{x:.3f}" for x in
              (whole, reduction, projection, reduction + projection)))


if __name__ == "__main__":
    main()
