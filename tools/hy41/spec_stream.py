#!/usr/bin/env python3
"""Measure matrix-only traversal with live target, routing and DFly addresses."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from replay_report import last_session
from spec_report import intervals, phases, report, same_scalar_work

ORDER = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
NAMES = ("Flat", "Layer", "Exchange", "Product")
EXPERT = 3 * 384 * 1536 * 3 // 2


def decode_trial(values, rows, expected):
    if len(values) < 8 or tuple(values[:8:2]) != expected or min(values[1:8:2]) <= 0:
        raise ValueError("missing or misordered time samples")
    durations = dict(zip(values[:8:2], values[1:8:2]))
    layers, i = [], 8
    while i < len(values):
        n = values[i]
        ids = tuple(values[i+1:i+n+1])
        if not 16 <= n <= rows*16 or len(set(ids)) != n or not 0 <= min(ids) <= max(ids) < 512:
            raise ValueError("invalid selected expert list")
        layers.append(ids)
        i += n+1
    if len(layers) != 41:
        raise ValueError("expected every routed layer")
    return tuple(layers), tuple(durations[i] for i in range(4))


def parse_stream(lines, rank, graphs, steps, n):
    shapes, fixed, routes, trials = {}, {}, defaultdict(dict), {}
    for line in lines:
        if not line.startswith("STREAM_"):
            continue
        category, owner, index, *parts = line.split()
        index = int(index)
        if int(owner) != rank:
            raise ValueError("wrong stream rank")
        v = list(map(int, parts))
        if category == "STREAM_TRIAL":
            graph, errors, *values = v
            if (errors or index in trials or index not in steps or index < n or
                    graph != steps[index][0][0]):
                raise ValueError("invalid strip verification or trial identity")
            expected = ORDER[(index//n-1 + index%n) % 4]
            trials[index] = decode_trial(values, graphs[graph][1], expected)
        elif category == "STREAM_SHAPE":
            rows, target, draft, matrices, strips, flat, groups, exchanges, products = v
            if (index in shapes or graphs[index][:2] != (1, rows) or min(target, draft, matrices) <= 0
                    or flat != 1 or not flat < groups < exchanges <= 240 or products <= exchanges
                    or strips*16384 < target + draft + 41*16*rows*EXPERT):
                raise ValueError("invalid stream matrix shape")
            shapes[index] = tuple(v)
        elif category == "STREAM_FIXED":
            if index in fixed or len(v) != 240 or min(v) < 0:
                raise ValueError("invalid fixed weight bins")
            fixed[index] = tuple(v)
        elif category == "STREAM_ROUTE":
            layer, position = v
            if layer in routes[index]:
                raise ValueError("duplicate route position")
            routes[index][layer] = position
        else:
            raise ValueError("unknown address trace")
    expected = {g for g, (slots, _, _) in graphs.items() if slots == 1}
    if (not expected or any(v.keys() != expected for v in (shapes, fixed, routes)) or
            trials.keys() != set(range(n, len(steps)))):
        raise ValueError("incomplete matrix trace")
    for g in expected:
        amounts = fixed[g]
        edges = [i//2 for i, label in enumerate(intervals(*graphs[g])) if label == "Experts"]
        if ((sum(amounts[:216]), sum(amounts[216:])) != shapes[g][1:3] or
                routes[g] != dict(enumerate(edges))):
            raise ValueError("matrix volume or router position mismatch")
    return shapes, fixed, routes, trials


def load(root, release, *, wire=False):
    graphs, ranks = report(root, release, ["series.json"], False, check_only=True)
    bursts = phases(root/"series.json")
    n = bursts[0]["engine"]["decode_steps"]
    if (len(bursts) != 5 or not 25 <= n <= 99 or
            any(p["engine"]["decode_steps"] != n or p["concurrency"] != 1 for p in bursts)):
        raise ValueError("expected conditioning and four scalar rotations")
    signature = entries = None
    results = [[] for _ in range(n)]
    for r, steps in enumerate(ranks):
        lines = last_session(root/f"serve_r{r}.log").splitlines()
        if wire != any(line.startswith("WIRE_LAYOUT ") for line in lines):
            raise ValueError("wrong replay type for report (spec_stream vs spec_wire)")
        shapes, fixed, routes, trials = parse_stream(lines, r, graphs, steps, n)
        for b in range(1, 5):
            path = []
            observations = []
            for i in range(n):
                k = b*n+i
                (g, _, a, z), _ = steps[k]
                path.append((graphs[g], a, z))
                ids, times = trials[k]
                observations.append((shapes[g], fixed[g], routes[g], ids))
                results[i].append(times)
            if signature is None:
                signature, entries = (bursts[b], path), observations
            if not same_scalar_work(signature, (bursts[b], path)) or entries != observations:
                raise ValueError("different paths, shapes, fixed ranges or route IDs")
    times = [tuple(map(mean, zip(*samples))) for samples in results]
    return signature, entries, times


def amounts(entry):
    shape, fixed, positions, layers = entry
    if len(positions) != len(layers) or len(fixed) != 240:
        raise ValueError("incomplete matrix demand")
    dynamic = [0] * len(fixed)
    for j, ids in enumerate(layers):
        at = positions[j]
        if not 0 <= at < 216 or dynamic[at]:
            raise ValueError("bad expert position")
        dynamic[at] = len(ids) * EXPERT
    if sum(fixed) != sum(shape[1:3]):
        raise ValueError("miscounted fixed matrix payload")
    return fixed, dynamic


def display(entries, times, rate, duration):
    by_kind = []
    for entry in entries:
        fixed, dynamic = amounts(entry)
        by_kind.append((sum(fixed[:217]), sum(dynamic), sum(fixed[217:])))
    total = sum(map(sum, by_kind))
    print(f"{len(entries)} steps per rank. Principal target / expert / draft GB",
          *(f"{sum(v)/1e9:.5f}" for v in zip(*by_kind)))
    print(f"{total/1e9:.5f} GB, {total/rate/1e6:.3f} ms at {rate:g} GB/s")
    print("Read-only walks. Mean per GPU, no useful computation or transfers.")
    print("Boundary    launches/step  time ms  payload GB/s  above control ms")
    for j, name in enumerate(NAMES):
        elapsed = sum(row[j] for row in times)
        count = mean(entry[0][5+j] for entry in entries)
        print(f"{name:12} {count:12.1f} {elapsed/1e6:8.3f} {total/elapsed:13.2f}"
              f" {(elapsed-total/rate)/1e6:17.3f}")
    if duration:
        print(f"Independent unsampled full decode {duration/1e6:.3f} ms, "
              f"{total/duration:.2f} matrix payload GB/s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--paired", type=Path, help="paired spec_trace counter boot")
    parser.add_argument("--stream-gbps", type=float, required=True)
    args = parser.parse_args()
    sig, entries, times = load(args.root, args.reference)
    duration = None
    if args.paired:
        from spec_counters import unprofiled
        other, ranks = unprofiled(args.paired, phases(args.reference/"free1.json")[0])
        if not same_scalar_work(sig, other):
            raise ValueError("unmatched path in independent boot")
        n = len(entries)
        duration = mean(r[2*n-1][1][-1] - r[n][1][0] for r in ranks)
    display(entries, times, args.stream_gbps, duration)


if __name__ == "__main__":
    main()
