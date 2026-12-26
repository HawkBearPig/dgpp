#!/usr/bin/env python3
"""Score a site and width rule on separate Hy4.1 complete-reply reports."""

import argparse
from pathlib import Path
from statistics import mean

from spec_interval import SLIDING


def read(lines, rotation):
    """Read paired sums, checking against the independently computed aggregate."""
    header, = (s.split() for s in lines if s.startswith("ReaderRun "))
    _, name, digest, sign, *shape = header
    if len(digest) != 64 or int(sign) != rotation or sorted(shape) != list("1234"):
        raise ValueError("different reader rotation or graph inventory")
    data, counts, totals = {}, {}, {}
    for line in lines:
        if line.startswith("ReaderSite ") and line.split()[1] != "graph,":
            graph, site, count, *cost = map(int, line.split()[1:])
            if graph not in range(4):
                raise ValueError("invalid reader graph")
            width = int(shape[graph])
            if ((site, width) in data or len(cost) != 4 or count <= 0 or count % 4
                    or counts.setdefault(width, count) != count):
                raise ValueError("invalid reader site or observation count")
            data[site, width] = cost
        if line.startswith("ReaderCost AtSelect Drain "):
            _, _, _, index, cost, _, _ = line.split()
            if int(index) in totals:
                raise ValueError("duplicate reader sweep")
            totals[int(index)] = float(cost)
    if (not counts or data.keys() != {(m, w) for m in SLIDING for w in counts}
            or set(totals) != set(range(1, 5))):
        raise ValueError("incomplete reader sites or sweeps")
    scale = sum(counts.values())*1e6
    for j, column in enumerate(zip(*data.values(), strict=True), 1):
        if abs(sum(column)/scale-totals[j]) > .0000051:
            raise ValueError("reader site costs do not reconcile")
    return name, digest, counts, data


def choose(first, second):
    """Enable the earlier reader only when it saved time in both training runs."""
    if first.keys() != second.keys():
        raise ValueError("different sites in the two rotations")
    return frozenset(k for k in first if sum(first[k]) < 0 and sum(second[k]) < 0)


def score(data, keep, counts):
    """Return ms per step in the changed intervals, including all unselected positions."""
    if not keep <= data.keys():
        raise ValueError("missing selected sites")
    scale = sum(counts.values())*1e6
    return [sum(data[key][j] for key in keep)/scale for j in range(4)]


def compare(forward, reverse, holdouts):
    first, second = (read(p.read_text().splitlines(), s) for p, s in ((forward, 1), (reverse, -1)))
    if first[0] == second[0] or first[1:3] != second[1:3]:
        raise ValueError("need two different rotations of one binary and workload")
    _, digest, counts, data = first
    selected = choose(data, second[3])
    for width in sorted(counts):
        print("Width", width, "positions", counts[width]//4,
              "sites", *(m for m in SLIDING if (m, width) in selected))
    print("Interval changes vs Drain, ms per step. Estimates add separately observed intervals.")
    seen = {first[0], second[0]}
    for path in holdouts:
        name, actual, other, test = read(path.read_text().splitlines(), 0)
        if name in seen or digest != actual or counts != other:
            raise ValueError("reused run, changed binary or different positions")
        seen.add(name)
        for label, keep in (("All", test.keys()), ("Selected", selected)):
            costs = score(test, keep, counts)
            print(name, label, f"{mean(costs):+.5f}", "by sweep", *(f"{x:+.5f}" for x in costs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("forward", type=Path)
    parser.add_argument("reverse", type=Path)
    parser.add_argument("holdouts", type=Path, nargs="*")
    compare(**vars(parser.parse_args()))
