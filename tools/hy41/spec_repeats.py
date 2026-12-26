#!/usr/bin/env python3
"""Compare complete speculative intervals at the same position over repeated cold replies."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from spec_bounds import TARGET, bounds
from spec_report import phases, report, same_scalar_work
from spec_skew import difference


def load(root, reference, paths=("series.json",)):
    graphs, ranks = report(root, reference, paths, False, check_only=True)
    replies = [p for path in paths for p in phases(root / path)]
    if len(replies) < 3 or any(p["concurrency"] != 1 for p in replies):
        raise ValueError("need conditioning and at least two scalar repeats")
    work, offsets = [], []
    i = 0
    for p in replies:
        offsets.append(i)
        n = p["engine"]["decode_steps"]
        path = [(graphs[g], a, b) for (g, _, a, b), _ in (ranks[0][j] for j in range(i, i+n))]
        work.append((p, path))
        i += n
    if len(work[1][1]) < 4 or any(not same_scalar_work(work[1], w) for w in work[2:]):
        raise ValueError("different measured positions, reply, proposals or target rows")
    return ranks, offsets[1:], work[1][1]


def step_ns(ranks, i):
    return mean(r[i+1][1][0] - r[i][1][0] for r in ranks)


def replacements(cases):
    """Descriptive matched comparison. Keep ordinary lag in the reference."""
    values = []
    missing = 0
    for observations in cases.values():
        common = [t for t, delayed in observations if not delayed]
        for t, delayed in observations:
            if delayed:
                if common:
                    values.append(t - median(common))
                else:
                    missing += 1
    return values, missing


def describe(ranks, offsets, path):
    spans, steps = defaultdict(list), []
    groups = []
    exposure = Counter()
    confirmed = 0
    eligible = range(1, len(path)-2)
    for start in offsets:
        last = {}
        for k in eligible:
            i = start + k
            steps.append(step_ns(ranks, i))
            ticks = [r[i][1][:2*TARGET+1] for r in ranks]
            for node in range(1, TARGET):
                j = node * 2 + 1
                times = [t[j-1:j+2] for t in ticks]
                d = difference(times)
                delayed = d.lead >= 50000
                spans[k, node].append((mean(c-a for a, _, c in times), delayed))
                for t in ticks:
                    exposure[7_000_000 <= t[j] % 20_000_000 < 10_000_000] += 1
                if not delayed:
                    continue
                r = d.rank
                confirmed += bounds(ticks, node, r, 8, 1000).margin.low > 0
                entry = ticks[r][j]
                if r not in last or entry - last[r][-1] > 10_000_000:
                    last[r] = []
                    groups.append(last[r])
                last[r].append(entry)
    values, missing = replacements(spans)
    print(f"{len(steps)} interior intervals, {len(steps)*(TARGET-1)} target exchanges after node 0.")
    print(f"{sum(map(len, groups))} leads ≥50 µs, {confirmed} bounded latest, {len(groups)} clusters.")
    print(f"Largest cluster {max(map(len, groups), default=0)} events.")
    print(f"Starts in [7,10) ms modulo 20 ms "
          f"{sum(7_000_000 <= g[0] % 20_000_000 < 10_000_000 for g in groups)}/{len(groups)}."
          f" All rank entries in band {exposure[True]}/{sum(exposure.values())}.")
    print(f"Step mean {mean(steps)/1e6:.4f} ms. Replacing {len(values)} selected intervals with"
          f" their matched ordinary medians changes this by {-sum(values)/len(steps)/1e6:+.4f} ms."
          f" {missing} unmatched.")
    print("Each interval spans previous local exit through current exit, averaged across ranks."
          " Retrospective selection does not measure achievable speedup.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    describe(*load(args.root, args.reference))
