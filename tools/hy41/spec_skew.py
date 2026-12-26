#!/usr/bin/env python3
"""Locate TP4 exchange imbalances relative to the work immediately before them."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean, median
from typing import NamedTuple

from spec_counters import unprofiled
from spec_report import intervals, phases, same_scalar_work


class Difference(NamedTuple):
    rank: int
    lead: int
    preceding: int
    exchange: int
    combined: int


def difference(times):
    """Compare local durations. An absolute GPU timestamp never leaves its own rank."""
    if len(times) != 4 or any(a > b or b > c for a, b, c in times):
        raise ValueError("need four ordered (previous exit, entry, exit) triples")
    before = [b - a for a, b, c in times]
    inside = [c - b for a, b, c in times]
    both = [c - a for a, b, c in times]
    first, second, *_ = sorted(range(4), key=inside.__getitem__)

    def excess(values):
        return values[first] - median(values[:first] + values[first + 1:])

    return Difference(first, inside[second] - inside[first],
                      excess(before), -excess(inside), excess(both))


def events(path, ranks):
    # Same 37 interior intervals as spec_counters on a 40-step code reply.
    n = len(path)
    for i in range(1, n - 2):
        graph, cursor, _ = path[i]
        ticks = [r[n + i][1] for r in ranks]
        names = intervals(*graph)
        for j in range(1, 433, 2):
            # For the first gather, the preceding interval starts at graph entry.
            d = difference([t[j - 1:j + 2] for t in ticks])
            yield d, names[j], cursor, j // 2


def describe(root, rows, thresholds, examples):
    print(f"{root.name}  {len(rows)} unprofiled target exchanges")
    print("Min lead (us)  Count  Shortest by rank     Preceding   Exchange   Combined (us)")
    for us in thresholds:
        chosen = [(d, label) for d, label, *_ in rows if d.lead >= us * 1000]
        counts = Counter(d.rank for d, _ in chosen)
        print(f"{us:13} {len(chosen):6}", *(f"{counts[r]:4}" for r in range(4)), end="")
        if not chosen:
            print()
            continue
        print(" ", *(f"{mean(values)/1000:10.2f}" for values in
                     zip(*(d[2:] for d, _ in chosen))))
        print("   ", dict(Counter(label for _, label in chosen).most_common()))
    if examples:
        print("Largest leads. Cursor, node, group, rank, preceding, exchange, combined (us)")
        for d, label, cursor, node in sorted(rows, key=lambda row: -row[0].lead)[:examples]:
            print(cursor, node, label, d.rank, *(f"{x/1000:.2f}" for x in d[2:]))


def report(roots, reference, thresholds, examples):
    if examples < 0 or not thresholds or min(thresholds) <= 0:
        raise ValueError("expected positive thresholds and a nonnegative example count")
    ref, = phases(reference)
    control = None
    for root in roots:
        work, ranks = unprofiled(root, ref)
        if control is not None and not same_scalar_work(control, work):
            raise ValueError("different speculative work across boots")
        control = work
        describe(root, list(events(work[1], ranks)), thresholds, examples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--reference", required=True, type=Path, help="release free1.json")
    parser.add_argument("--threshold-us", type=int, nargs="+", default=[25, 50, 100])
    parser.add_argument("--examples", type=int, default=3)
    args = parser.parse_args()
    report(args.directories, args.reference, args.threshold_us, args.examples)
