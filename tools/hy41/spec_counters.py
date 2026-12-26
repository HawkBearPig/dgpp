#!/usr/bin/env python3
"""Partition single-client TP4 speculative read misses using calibrated GPU intervals."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from decode_sweep import BandwidthProfile
from phase_report import Counters, align_clock, integrate, print_intervals
from replay_report import last_session, signature
from spec_report import intervals, phases, rank_data, same_scalar_work, summary


def layout(shape, detail):
    names = intervals(*shape)
    if not detail:
        names[1:433:2] = ["Exchange"] * 216
        names[434:] = ["Draft"] * (len(names) - 434)
        names = ["Attention" if n in ("Sliding", "Indexed") else n for n in names]
    return names + ["Between"]


def match(graphs, steps, bursts, reference):
    """Require the same prompt, reply, proposals by depth, shape and cursor path."""
    n = bursts[0]["engine"]["decode_steps"]
    if n < 4 or len(bursts) != 3 or len(steps) != 3 * n:
        raise ValueError("expected conditioning, unprofiled and profiled bursts")
    runs = []
    for index, item in enumerate(bursts):
        if signature(item)[3:] != signature(reference)[3:]:
            raise ValueError("wrong prompt or reply")
        summary([item])
        engine = item["engine"]
        if (item["concurrency"] != 1 or len(item["requests"]) != 1 or
                engine["decode_rows"] != n or engine["decode_steps"] != n):
            raise ValueError("expected equal-length single-client traces")
        cursor = engine["prompt_tokens"]
        sequence = []
        for k in range(index * n, (index + 1) * n):
            (graph, arm, start, end), _ = steps[k]
            slots, rows, sizes = graphs[graph]
            if slots != 1 or arm or start != cursor:
                raise ValueError("unexpected speculative branch, batch or cursor")
            sequence.append((rows, start, end, sizes))
            cursor = end
        spec = engine["spec_decode"]
        if (spec["attempts"] != [sum(r > i for r, *_ in sequence) for i in (1, 2, 3)] or
                spec["accepts"] != [sum(b - a > i for _, a, b, _ in sequence) for i in (1, 2, 3)]):
            raise ValueError("speculative statistics disagree with trace")
        runs.append((item, sequence))
    if not same_scalar_work(*runs[1:]):
        raise ValueError("unmatched speculative work")
    return n


def calibration(lines, rank, steps, n):
    data = defaultdict(dict)
    # The scheduler is still adapting during the conditioning request.
    # Exclude that entire request before pairing the two measured ones.
    data[1, "PHASES"] = {i-n: list(ts) for i, (_, ts) in steps.items() if i >= n}
    for line in lines:
        if line.startswith(("CALIBRATE ", "PULSES ")):
            kind, *fields = line.split()
            owner, width, index, *marks = map(int, fields)
            if owner != rank or width != 1 or index in data[1, kind]:
                raise ValueError("wrong rank, width or duplicate clock record")
            data[1, kind][index] = marks
    starts = {0, n, 2*n}
    if (set(data[1, "CALIBRATE"]) != starts or
            set(data[1, "PULSES"]) != starts | {i+n-1 for i in starts}):
        raise ValueError("calibration does not bracket the three bursts")
    for key in ("CALIBRATE", "PULSES"):
        data[1, key] = {i-n: t for i, t in data[1, key].items() if i >= n}
    return data


def unprofiled(root, ref):
    graphs, ranks = rank_data(root)
    condition, = phases(root / "condition.json")
    free, = phases(root / "free1.json")
    pm, = phases(root / "pm1.json")
    n = match(graphs, ranks[0], (condition, free, pm), ref)
    path = []
    for i in range(n, 2 * n):
        (graph, _, a, b), _ = ranks[0][i]
        path.append((graphs[graph], a, b))
    return (free, path), ranks


def savings(base, current, layouts):
    """Time the same interior steps across boots, including the gap to the next graph."""
    (before, old), (after, new) = base, current
    if not same_scalar_work(before, after):
        raise ValueError("different speculative work across boots")
    n = len(layouts)
    if n != len(after[1]) or len(old) != 4 or len(new) != 4:
        raise ValueError("incomplete TP4 comparison")
    results = defaultdict(list)
    for i in range(1, n - 2):
        values = Counter()
        for sign, ranks in ((1, old), (-1, new)):
            for rank in ranks:
                ticks = list(rank[n + i][1]) + [rank[n + i + 1][1][0]]
                if len(ticks) != len(layouts[i]) + 1 or ticks[-1] <= ticks[-2]:
                    raise ValueError("invalid unprofiled step")
                for j, key in enumerate(layouts[i]):
                    values[key] += sign * (ticks[j+1] - ticks[j])
        values["Total"] = sum(values.values())
        for key, ticks in values.items():
            results[key].append(ticks / 4e6)
    return results


def complete_burst(rows, n, counters, convert):
    """Include both edge graphs and every gap, excluding the calibration trains."""
    if set(rows) != set(range(2*n)) or n < 4:
        raise ValueError("need two complete decode bursts")
    start, stop = rows[n][0], rows[2*n-1][-1]
    plain = rows[n-1][-1] - rows[0][0]
    a, b = convert(start), convert(stop)
    if plain <= 0 or b <= a:
        raise ValueError("invalid full decode interval")
    return plain, stop-start, counters.at(b) - counters.at(a)


def compare(root, reference, rank_files, rate, detail=False, baseline=None):
    if len({p.resolve() for p in rank_files}) != 4:
        raise ValueError("expected four distinct counter files in rank order")
    ref, = phases(reference)
    current = unprofiled(root, ref)
    (free, path), ranks = current
    layouts = [layout(graph, detail) for graph, _, _ in path]
    n = len(layouts)
    if baseline is not None:
        delta = savings(unprofiled(baseline, ref), current, layouts)
        print(f"Matched {n} steps across boots. Unprofiled ms saved per interior step.")
        print("Interval       Mean    Median   Wins")
        for key, values in delta.items():
            print(f"{key:12} {mean(values):7.3f} {median(values):9.3f} {sum(x > 0 for x in values):6}")
    results, full = [], []
    profile = BandwidthProfile(rate)
    for rank, path in enumerate(rank_files):
        lines = last_session(root / f"serve_r{rank}.log").splitlines()
        data = calibration(lines, rank, ranks[rank], n)
        with path.open() as f:
            counters = Counters(f)
        convert = align_clock(rank, 1, counters, data, n)
        results.append(integrate(rank, 1, counters, data, n, layouts, profile, convert=convert))
        full.append(complete_burst(data[1, "PHASES"], n, counters, convert))
        del counters
    plain, sampled, volume = map(mean, zip(*full))
    committed = free["engine"]["decode_tokens"]
    if committed <= 0:
        raise ValueError("no committed decode tokens")
    print(f"Full decode, {committed} committed tokens, {n} launches per GPU."
          f" Plain {plain/1e6:.3f} ms, sampled {sampled/1e6:.3f} ms."
          f" Sampled L2 read misses {volume/1e9:.4f} GB, {volume/1e9/committed:.5f} GB/token,"
          f" {volume/sampled:.2f} GB/s. Estimate without sampling {volume/plain:.2f} GB/s.")
    print(f"Matched {n} scalar steps. Accounting for {n - 3} interior step intervals per GPU.")
    print_intervals({1: results}, rate, "Reqs")
    profile.report({1: n - 3}, len(ranks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, help="log directory with condition.json, free1.json and pm1.json")
    parser.add_argument("reference", type=Path, help="ordinary release cold burst JSON")
    parser.add_argument("counters", type=Path, nargs=4, help="PM samples in rank order")
    parser.add_argument("--stream-gbps", type=float, required=True, help="per-GPU read rate")
    parser.add_argument("--detail", action="store_true", help="split exchanges and drafting")
    parser.add_argument("--baseline", type=Path, help="compare to a second calibrated trace directory")
    args = parser.parse_args()
    compare(args.log, args.reference, args.counters, args.stream_gbps, args.detail, args.baseline)
