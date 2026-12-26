#!/usr/bin/env python3
"""Measure the cost of routed work on speculative rows with known future rejections."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from replay_report import last_session
from spec_repeats import step_ns
from spec_report import intervals, phases, report, same_scalar_work

ORDER = ((0, 1, 2, 3), (3, 2, 1, 0), (2, 3, 0, 1), (1, 0, 3, 2))
ARMS = [0, 0] + [arm for sweep in ORDER for arm in sweep]


def check_markers(lines, rank, graphs):
    expected = {(rank, g, rows, 41) for g, (slots, rows, _) in graphs.items()
                if slots == 1 and rows >= 2}
    actual = [tuple(map(int, line.split()[1:])) for line in lines if line.startswith("SPEC_SUFFIX ")]
    if not expected or set(actual) != expected or len(actual) != len(expected):
        raise ValueError("missing, duplicate or inconsistent expert replay graph")


def check_schedule(graphs, steps, replies):
    n = replies[0]["engine"]["decode_steps"] if replies else 0
    if (not 25 <= n <= 99 or len(steps) != len(ARMS) * n or len(replies) != len(ARMS) or
            any(p["engine"]["decode_steps"] != n or p["concurrency"] != 1 for p in replies)):
        raise ValueError("need conditioning, a recording and four sweeps of four cold requests")
    recorded = None
    for b, expected in enumerate(ARMS):
        path = []
        for i in range(b * n, (b + 1) * n):
            (g, arm, start, end), _ = steps[i]
            slots, rows, _ = graphs[g]
            if slots != 1 or arm != (expected if rows > 1 else 0):
                raise ValueError("unexpected suffix mask schedule")
            path.append((graphs[g], start, end))
        if b == 1:
            recorded = replies[b], path
        if b > 1 and not same_scalar_work(recorded, (replies[b], path)):
            raise ValueError("measured reply does not reproduce the recorded speculative path")
    return recorded[1]


def pairs(path, ranks):
    """Group the same position under all four schedules within each sweep."""
    n = len(path)
    for k in range(1, n - 2):
        shape, start, end = path[k]
        experts = [j for j, name in enumerate(intervals(*shape)) if name == "Experts"]
        if len(experts) != 41:
            raise ValueError("unexpected routed layer count")
        for sweep, order in enumerate(ORDER):
            group = {}
            for j, arm in enumerate(order):
                i = (2 + sweep * 4 + j) * n + k
                ticks = [r[i][1] for r in ranks]
                routed = mean(sum(t[h+1] - t[h] for h in experts) for t in ticks)
                group[arm] = step_ns(ranks, i) / 1e6, routed / 1e6
            yield shape[1] - (end - start), sweep, group


def describe(path, ranks, replies):
    data = list(pairs(path, ranks))
    print("Future acceptance lengths. Diagnostic only. All times in ms.")
    print("Arm   Engine step   Interior   Experts   Step saved across four sweeps")
    for a in range(4):
        engine = [p["engine"]["step_ms"] / len(path) for arm, p in zip(ARMS[2:], replies[2:]) if arm == a]
        full, expert = zip(*(g[a] for _, _, g in data))
        savings = [mean(g[0][0] - g[a][0] for _, s, g in data if s == b) for b in range(4)]
        print(f"{a:3} {mean(engine):13.4f} {mean(full):10.4f} {mean(expert):9.4f}",
              *(f"{x:8.4f}" for x in savings))
    strata = defaultdict(list)
    for dropped, _, g in data:
        strata[dropped].append(g)
    print("Removed rows  Pairs   Whole step saved by arm   Expert interval saved by arm    Wins by arm")
    for dropped, group in [("all", [g for _, _, g in data]), *sorted(strata.items())]:
        savings = [mean(g[0][j] - g[a][j] for g in group) for j in (0, 1) for a in (1, 2, 3)]
        wins = [sum(g[0][0] > g[a][0] for g in group) for a in (1, 2, 3)]
        print(f"{dropped!s:>12} {len(group):6}", *(f"{x:8.4f}" for x in savings), *wins)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    graphs, ranks = report(args.root, args.reference, ["series.json"], True, check_only=True)
    for rank in range(4):
        check_markers(last_session(args.root / f"serve_r{rank}.log").splitlines(), rank, graphs)
    replies = phases(args.root / "series.json")
    path = check_schedule(graphs, ranks[0], replies)
    describe(path, ranks, replies)


if __name__ == "__main__":
    main()
