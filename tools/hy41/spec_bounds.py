#!/usr/bin/env python3
"""Bound TP4 entry and exit skew without synchronizing clocks or assuming equal link times.

Use only successful full-peer target folds and quarter gathers. In bus_kernel.cu,
block zero stamps gt_start before publishing ready. The engine waits for every
block before posting. Each receiver must prove data from every peer before its
last block stamps gt_done. Thus every entry precedes every exit for that message.
These stamps follow the PDL wait and precede completion publication respectively.
Neither a launch timestamp nor the host's return from posting has this property.

Within each short window model GPU time as real time plus a rank-specific offset.
Optional slack bounds the error of any cross-rank timestamp difference due to
drift or sampling uncertainty, in ns. Feasibility is necessary but cannot verify
this assumption. Never carry offsets across graph launches.
"""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean, median
from typing import NamedTuple

from spec_counters import unprofiled
from spec_report import phases, same_scalar_work
from spec_skew import Difference, events as skew_events

RANKS = range(4)
TARGET = 216
MS = 1_000_000  # GPU clocks are integer nanoseconds.


class Bound(NamedTuple):
    low: int
    high: int


class Skew(NamedTuple):
    anchor: Bound  # Previous exit or, at node zero, graph entry.
    entry: Bound   # Relative to the median of the three peers.
    exit: Bound
    margin: Bound  # Entry relative to the latest of the three peers.


class Event(NamedTuple):
    cursor: int
    node: int
    group: str
    local: Difference
    skew: Skew


class Arrival(NamedTuple):
    rank: int
    step: int  # Zero-based launch index within the unprofiled request.
    previous: int
    entry: int

    def in_phase(self):
        return 7 * MS <= self.entry % (20 * MS) < 10 * MS


def clusters(rows, path, ranks):
    """Group local entry times by rank. Singletons count as clusters.

    Use the same duration lead as spec_skew, independent of the clock-bound
    radius. Omit node zero because its preceding marker is a graph launch.
    """
    n = len(path)
    steps = {path[i][1]: i for i in range(1, n - 2)}
    arrivals = []
    for e in rows:
        if not e.node or e.local.lead < 50_000:
            continue
        step = steps[e.cursor]
        t = ranks[e.local.rank][n + step][1]
        k = 2 * e.node
        arrivals.append(Arrival(e.local.rank, step, t[k], t[k + 1]))
    groups = []
    # Order by rank first. Times from different GPUs are never compared.
    for a in sorted(arrivals, key=lambda a: (a.rank, a.entry)):
        if (not groups or groups[-1][-1].rank != a.rank
                or a.entry - groups[-1][-1].entry > 10 * MS):
            groups.append([])
        groups[-1].append(a)
    # Ties retain rank order, then earliest entry within that rank.
    return sorted(groups, key=len, reverse=True)


def elapsed(ranks, steps):
    """Mean of four local start-to-next-start durations, including the graph gap."""
    if len(ranks) != 4 or steps < 4:
        raise ValueError("expected four ranks and at least one interior interval")
    times = {}
    for i in range(1, steps - 2):
        k = steps + i
        durations = [r[k + 1][1][0] - r[k][1][0] for r in ranks]
        if min(durations) <= 0:
            raise ValueError("unordered graph entries")
        times[i] = mean(durations)
    return times


def matched_times(control, current, largest):
    """Partition complete matched steps, including both endpoints of the selected range."""
    if current.keys() != control.keys():
        raise ValueError("different interior step intervals")
    selected = set(range(largest[0].step, largest[-1].step + 1)) if largest else set()
    if largest and (not selected or not selected <= current.keys()):
        raise ValueError("cluster outside interior steps")
    for name, steps in (("Cluster", selected), ("Other", current.keys() - selected),
                        ("Total", current.keys())):
        if steps:
            yield name, len(steps), sum(control[i] for i in steps), sum(current[i] for i in steps)


def describe_clusters(groups, control_name, control, current):
    print("Local leads ≥50 µs, excluding graph starts. Maximum entry gap 10 ms per rank.")
    print("Cluster counts include single events. A cluster starts at its first GPU entry.")
    print("Exploratory phase uses each GPU's own entry time modulo 20 ms.")
    print("Rank   Events  Clusters   Events in [7,10) ms   Cluster starts in [7,10) ms")
    for r in (*RANKS, None):
        subset = [g for g in groups if r is None or g[0].rank == r]
        print(f"{'All' if r is None else r!s:4} {sum(map(len, subset)):8} {len(subset):9}",
              f"{sum(a.in_phase() for g in subset for a in g):21}",
              f"{sum(g[0].in_phase() for g in subset):26}")
    largest = groups[0] if groups else []
    if largest:
        first, last = largest[0], largest[-1]
        print(f"Largest cluster on rank {first.rank}, {len(largest)} events in steps "
              f"{first.step}–{last.step} (zero-based, inclusive), "
              f"{(last.entry - first.previous) / MS:.3f} ms from first prior exit to last entry.")
    print(f"Complete start-to-start intervals vs {control_name}. Selection is retrospective.")
    print("Differences include all work in the selected steps and cannot establish causation.")
    print("Range    Steps   Control ms   Current ms   Difference ms   Difference ms/step")
    for name, count, a, b in matched_times(control, current, largest):
        print(f"{name:8} {count:5} {a / MS:12.3f} {b / MS:12.3f} {(b-a) / MS:+15.3f}"
              f" {(b-a) / (count*MS):+20.3f}")


def bounds(ticks, node, rank, radius, slack_ns=0):
    """Four vectors of [graph start, entry, exit, ...] in integer ns, one graph.

    Fit the offsets on neighboring exchanges only. The selected node is held
    out even at either end, where only one side of the window is available.
    """
    if (len(ticks) != 4 or len({len(t) for t in ticks}) != 1 or len(ticks[0]) % 2 != 1
            or len(ticks[0]) < 5 or rank not in RANKS or radius < 1 or slack_ns < 0):
        raise ValueError("expected TP4 graph start and pairs, valid rank, radius and slack")
    count = len(ticks[0]) // 2
    if not 0 <= node < count:
        raise ValueError("node outside graph")
    begin, end = max(0, node - radius), min(count, node + radius + 1)
    j = 2 * node + 1
    window = range(2 * begin + 1, 2 * end, 2)
    for t in ticks:
        if any(not t[k - 1] <= t[k] <= t[k + 1] for k in window):
            raise ValueError("unordered exchange timestamps")

    # Offset[a] - offset[b] >= entry[a] - exit[b]. The reverse edge
    # gives the upper bound. Propagate through all four ranks, including
    # constraints contributed by different messages on different edges.
    neighbors = [k for k in window if k != j]
    lower = [[0 if a == b else
              max(ticks[a][k] - ticks[b][k + 1] for k in neighbors) - slack_ns
              for b in RANKS] for a in RANKS]
    for via in RANKS:
        for a in RANKS:
            for b in RANKS:
                lower[a][b] = max(lower[a][b], lower[a][via] + lower[via][b])
    if any(lower[a][a] > 0 for a in RANKS):
        raise ValueError("inconsistent neighboring clock constraints")
    if any(ticks[a][j] - ticks[b][j + 1] + lower[b][a] > slack_ns
           for a in RANKS for b in RANKS if a != b):
        raise ValueError("held-out exchange violates neighboring clock bounds")

    def relative(k, aggregate=median):
        # Apply the error allowance again to the timestamp being estimated.
        # The median and minimum are monotone in each of the three gaps.
        lo, hi = [], []
        for peer in RANKS:
            if peer != rank:
                gap = ticks[rank][k] - ticks[peer][k]
                lo.append(gap + lower[peer][rank] - slack_ns)
                hi.append(gap - lower[rank][peer] + slack_ns)
        return Bound(aggregate(lo), aggregate(hi))

    return Skew(relative(j - 1), relative(j), relative(j + 1), relative(j, min))


def events(path, ranks, radius, slack_ns=0):
    """Use exactly the interior launches and shortest-rank selection of spec_skew."""
    n = len(path)
    # The verified scalar cursor advances at every step. Omit the verifier,
    # draft and graph exit, even for a window at the last target exchange.
    windows = {path[i][1]: [r[n + i][1][:2 * TARGET + 1] for r in ranks]
               for i in range(1, n - 2)}
    if len(windows) != n - 3:
        raise ValueError("missing or repeated scalar cursor")
    for local, group, cursor, node in skew_events(path, ranks):
        try:
            skew = bounds(windows[cursor], node, local.rank, radius, slack_ns)
        except ValueError as exc:
            raise ValueError(f"cursor {cursor}, node {node}, radius {radius}: {exc}") from exc
        yield Event(cursor, node, group, local, skew)


def averaged(spans):
    """Enclose the mean, retaining the two endpoints separately."""
    lo, hi = zip(*spans)
    return f"[{mean(lo)/1000:.2f},{mean(hi)/1000:.2f}]"


def describe(rows, radius, thresholds, examples):
    print(f"±{radius} neighbors, {len(rows)} held-out checks passed. Positive means later.")
    print("Latest means later than every peer. By T requires at least T µs of entry margin.")
    print("Early exits use the peer median. Brackets bound mean skew vs that median, in µs.")
    print("T (µs)  Anchor   Count  Latest  By T  Early exit   Anchor skew   Entry skew   Exit skew")
    for us in thresholds:
        chosen = [e for e in rows if e.local.lead >= us * 1000]
        for first in (False, True):
            group = [e.skew for e in chosen if (e.node == 0) == first]
            if not group:
                continue
            print(f"{us:6}  {'Start' if first else 'PrevEnd':7} {len(group):6}",
                  f"{sum(s.margin.low > 0 for s in group):7}",
                  f"{sum(s.margin.low >= us * 1000 for s in group):5}",
                  f"{sum(s.exit.high < 0 for s in group):11}",
                  *(averaged(col) for col in list(zip(*group))[:3]))
        counts = Counter(e.local.rank for e in chosen if e.skew.margin.low > 0)
        print(f"  {us} µs, {len(chosen)} selected, latest by rank 0–3", *(counts[r] for r in RANKS))
    if examples:
        print("Cursor node group rank lead (µs)   Anchor   Entry   Exit   Margin (µs)")
        for e in sorted(rows, key=lambda x: -x.local.lead)[:examples]:
            print(e.cursor, e.node, e.group, e.local.rank, f"{e.local.lead/1000:.2f}",
                  *(f"[{b.low/1000:.2f},{b.high/1000:.2f}]" for b in e.skew))


def report(roots, reference, thresholds, radii, slack_ns, examples, show_clusters=False):
    if (examples < 0 or slack_ns < 0 or not thresholds or min(thresholds) <= 0
            or not radii or min(radii) < 1):
        raise ValueError("need positive thresholds and radii, nonnegative slack and examples")
    ref, = phases(reference)
    control = None
    for root in roots:
        work, ranks = unprofiled(root, ref)
        if control is None:
            control = work
            if show_clusters:
                control_name = root.name
                baseline = elapsed(ranks, len(work[1]))
        elif not same_scalar_work(control, work):
            raise ValueError("different speculative work across boots")
        print(f"{root.name}  Unprofiled TP4 target. Local offset assumption, {slack_ns} ns slack.")
        for radius in radii:
            rows = list(events(work[1], ranks, radius, slack_ns))
            describe(rows, radius, thresholds, examples)
        if show_clusters:
            describe_clusters(clusters(rows, work[1], ranks), control_name, baseline,
                              elapsed(ranks, len(work[1])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--reference", required=True, type=Path, help="release free1.json")
    parser.add_argument("--threshold-us", type=int, nargs="+", default=[25, 50, 100])
    parser.add_argument("--neighbors", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--slack-ns", type=int, default=0, help="pairwise clock error allowance")
    parser.add_argument("--examples", type=int, default=3)
    parser.add_argument("--clusters", action="store_true",
                        help="group ≥50 µs leads and compare full steps with the first directory")
    args = parser.parse_args()
    report(args.directories, args.reference, args.threshold_us, args.neighbors,
           args.slack_ns, args.examples, args.clusters)
