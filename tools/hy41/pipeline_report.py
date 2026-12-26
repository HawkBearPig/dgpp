#!/usr/bin/env python3
"""Check matched TP4 schedules and estimate the cost of fixed expert placement."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean, median

from replay_report import PACKED_TILE_BYTES, last_session, signature


LAYERS, EXPERTS, TOP_K = 41, 512, 16
MODES = ("original", "unrestricted", "paced", "late", "omit")
STEPS = {1: 99, 8: 47}


def arm(step, length):
    repeat, pos = divmod(step, length)
    if repeat == 0:
        return -1
    width = len(MODES)
    return (min(repeat - 1, 2 * width - repeat) + pos) % width


def selections(ids, rows):
    """Return active experts per layer, charging one read per distinct expert."""
    if len(ids) != LAYERS * TOP_K * rows or min(ids) < 0 or max(ids) >= EXPERTS:
        raise ValueError("bad expert ID or route count")
    if any(len(set(ids[i:i + TOP_K])) != TOP_K for i in range(0, len(ids), TOP_K)):
        raise ValueError("duplicate expert for one token")
    n = rows * TOP_K
    return tuple(frozenset(ids[i:i + n]) for i in range(0, len(ids), n))


def read_rank(root, rank):
    times, routes = {}, {}
    for line in last_session(root / f"serve_r{rank}.log").splitlines():
        if not line.startswith("HY41_PIPE "):
            continue
        _, kind, owner, width, index, *data = line.split()
        rows, step = int(width), int(index)
        n = STEPS[rows]
        if int(owner) != rank or not 0 <= step < n * (1 + 2 * len(MODES)):
            raise ValueError(f"bad rank or step on rank {rank}")
        if kind == "time":
            mode, event, inner = data
            samples = times.setdefault(rows, [])
            if (len(samples) != step or int(mode) != arm(step, n)
                    or not 0 < float(event) < 30000 or not 0 <= float(inner) < 30000):
                raise ValueError(f"incomplete or invalid timing on rank {rank} step {step}")
            samples.append((float(event), float(inner)))
        elif kind == "routes":
            recorded = routes.setdefault(rows, [])
            if step >= n or len(recorded) != step:
                raise ValueError(f"unexpected route record on rank {rank}")
            recorded.append(tuple(map(int, data)))
        else:
            raise ValueError(f"failed diagnostic on rank {rank}: {line[:120]}")
    if not times or times.keys() != routes.keys():
        raise ValueError(f"incomplete rank {rank}")
    for rows in times:
        n = STEPS[rows]
        if len(times[rows]) != n * (1 + 2 * len(MODES)) or len(routes[rows]) != n:
            raise ValueError(f"incomplete {rows}-row run on rank {rank}")
    return times, routes


def paired(samples, steps):
    """Pair each forward and reverse comparison at the same token position."""
    k = len(MODES)
    for pos in range(1, steps - 1):
        by_mode = [[] for _ in MODES]
        for repeat in range(1, 2 * k + 1):
            i = repeat * steps + pos
            by_mode[arm(i, steps)].append(samples[i])
        yield [[x - y for x, y in zip(mode, by_mode[0])] for mode in by_mode]


def fit_layer(training, groups):
    """Balance co-activations on even positions subject to equal resident capacity."""
    active = [[] for _ in range(EXPERTS)]
    for i, layer in enumerate(training):
        for e in layer:
            active[e].append(i)
    load = [[0] * len(training) for _ in range(groups)]
    total, count = [0] * groups, [0] * groups
    owner = [0] * EXPERTS
    for expert in sorted(range(EXPERTS), key=lambda e: -len(active[e])):
        # Greedily minimize the increase in sum of squared per-position loads.
        positions = active[expert]
        chosen = min((g for g in range(groups) if count[g] < EXPERTS // groups),
                     key=lambda g: (sum(load[g][i] for i in positions), total[g], count[g], g))
        owner[expert] = chosen
        count[chosen] += 1
        total[chosen] += len(positions)
        for i in positions:
            load[chosen][i] += 1
    return owner


def placement(routes, groups):
    """Sum the busiest owner's packed payload independently at each layer."""
    work = Counter()
    for sequence in zip(*routes):
        fit = fit_layer(sequence[::2], groups)
        for active in sequence[1::2]:
            n = len(active)
            work["TP4"] += n
            work["ideal"] += groups * ((n + groups - 1) // groups)
            work["striped"] += groups * max(Counter(e % groups for e in active).values())
            work["block"] += groups * max(Counter(e * groups // EXPERTS for e in active).values())
            work["fitted"] += groups * max(Counter(fit[e] for e in active).values())
    return work


def summarize(root, pairs):
    streams = [(root / f"serve_rank{r}.ops").read_bytes() for r in range(4)]
    if not streams[0] or any(s != streams[0] for s in streams):
        raise ValueError("missing or different operation streams")
    records = [read_rank(root, rank) for rank in range(4)]
    times, routes = records[0]
    if any(t.keys() != times.keys() or r != routes for t, r in records[1:]):
        raise ValueError("rank widths or recorded routes differ")

    verified = set()
    for measured, control in pairs:
        phases = json.loads(measured.read_text())["phases"]
        reference, = json.loads(control.read_text())["phases"]
        expected = signature(reference)
        rows = len(reference["requests"])
        n = STEPS[rows]
        if (rows not in times or rows in verified or expected[:3] != (n, n * rows, n * rows)
                or len(phases) != 2 * len(MODES) + 1 or any(signature(p) != expected for p in phases)):
            raise ValueError("expected eleven repetitions matching the cold plain control")
        verified.add(rows)
    if verified != set(times):
        raise ValueError("supply --matched for every observed width")

    for rows in sorted(times):
        n = STEPS[rows]
        selected = [selections(ids, rows) for ids in routes[rows]]
        gb = mean(sum(map(len, step)) for step in selected) * PACKED_TILE_BYTES / 1e9
        print(f"Rows {rows}, {n} positions, {gb:.4f} GB packed routed weights per rank")
        samples = list(zip(*(t[rows] for t, _ in records)))
        for k, name in enumerate(("Full CUDA graph", "Second exchange to sampler")):
            values = [mean(pair[k] for pair in sample) for sample in samples]
            if any(not v for v in values[n:]):
                if k:
                    print("Incomplete inner timestamps, skipping the secondary measure")
                    continue
                raise ValueError("missing full-graph timing")
            print(name, "paired median change in ms (forward, reverse, combined)")
            for mode, results in zip(MODES[1:], list(zip(*paired(values, n)))[1:]):
                fwd, rev = map(median, zip(*results))
                print(f"{mode:14} {fwd:+8.3f} {rev:+8.3f} {median(map(mean, results)):+8.3f}")
        print("Peak group packed bytes relative to TP4, summed over layers on held-out positions")
        for groups in (2, 4):
            work = placement(selected, groups)
            print(f"{groups} groups", " ".join(f"{k}={v / work['TP4']:.4f}"
                                               for k, v in work.items()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log_dir", type=Path)
    parser.add_argument("--matched", action="append", nargs=2, type=Path, required=True,
                        metavar=("ELEVEN_REPETITIONS", "PLAIN_CONTROL"))
    args = parser.parse_args()
    summarize(args.log_dir, args.matched)
