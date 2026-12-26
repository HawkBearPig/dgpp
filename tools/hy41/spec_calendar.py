#!/usr/bin/env python3
"""Compare equal-byte weight schedules on complete TP4 speculative graphs.

Use DGPP_HY41_BURST_STEPS=43 and 18 identical cold scalar requests in
series.json. The first two condition the scheduler. In a separate run,
DGPP_HY41_CALENDAR_CONTROL=1 replaces CurrentProtected with SameLoop.
For PM diagnostics, also set DGPP_HY41_TRACE_STEPS=43 and bracket the
last --sampled-sweeps complete rotations with all four read counters.
"""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from typing import NamedTuple

from phase_report import Counters, align_clock
from replay_report import last_session
from spec_report import check_hybrid_counts, intervals, phases, report
from spec_staged import ARMS, ORDER, check_schedule, complete_ms

MIB = 1 << 20


class Calendar(NamedTuple):
    control: bool
    prefix: int
    requested: int
    reserve: int
    moved: int
    payloads: tuple


def check_markers(lines, rank, graphs):
    layouts, arms, graphs_seen, limits = {}, {}, {}, {}
    for line in lines:
        if not line.startswith(("SPEC_CALENDAR", "SPEC_L2_LIMIT ")):
            continue
        tag, *values = line.split()
        owner, graph, *fields = map(int, values)
        if owner != rank or graph not in graphs or graphs[graph][0] != 1:
            raise ValueError("wrong calendar rank or graph")
        key = graph
        if tag == "SPEC_CALENDAR":
            records = graphs_seen
        elif tag == "SPEC_L2_LIMIT":
            records = limits
        elif tag == "SPEC_CALENDAR_LAYOUT":
            records = layouts
        elif tag == "SPEC_CALENDAR_ARM":
            arm, *fields = fields
            key = graph, arm
            records = arms
        else:
            raise ValueError("unknown calendar marker")
        if key in records:
            raise ValueError("duplicate calendar record")
        records[key] = tuple(fields)
    expected = {g for g, shape in graphs.items() if shape[0] == 1}
    if (not expected or set(graphs_seen) != expected or set(layouts) != expected or
            (limits and set(limits) != expected) or
            set(arms) != {(g, a) for g in expected for a in (1, 2, 3)}):
        raise ValueError("missing or extra calendar graph or arm")
    modes, payloads = set(), {}
    for g in expected:
        slots, rows, readers, payload, windows, moved, reserve = graphs_seen[g]
        chain, custom, experts, hybrid, prefix, control = layouts[g]
        # The initial build accepted only an exact set-aside. Drivers
        # may round that limit to a hardware-specific allocation size.
        requested, actual = limits.get(g, (reserve, reserve))
        if (graphs[g][:2] != (slots, rows) or rows not in range(1, 5) or
                readers != (465, 466, 384, 384)[rows-1] or windows != 176 or
                (chain, custom) != ((300, 41) if rows >= 3 else (382, 0)) or
                (experts, hybrid) != (41, 37)):
            raise ValueError("unexpected calendar topology")
        if (control not in (0, 1) or not 0 < prefix <= MIB or prefix % 65536 or
                moved != prefix * (windows - 1) or moved >= payload or payload % 16 or
                not prefix <= requested <= 18 * MIB or requested % MIB or
                not prefix <= reserve <= 18 * MIB or actual != reserve):
            raise ValueError("invalid calendar byte budget")
        if (arms[g, 1] != ((windows, 0, 0) if control else (0, 0, moved)) or
                arms[g, 2] != (windows, moved, 0) or arms[g, 3] != (windows, moved, moved)):
            raise ValueError("wrong replacement, advance or protection")
        if payloads.setdefault(rows, payload) != payload:
            raise ValueError("reader volume changed across captures of the same width")
        modes.add((bool(control), prefix, requested, reserve, moved))
    if len(modes) != 1:
        raise ValueError("calendar changed across graphs")
    return Calendar(*modes.pop(), tuple(sorted(payloads.items())))


def clock_markers(lines, rank, n, replies=len(ARMS)):
    records = defaultdict(dict)
    for line in lines:
        if line.startswith(("CALIBRATE ", "PULSES ")):
            tag, *fields = line.split()
            r, width, i, *values = map(int, fields)
            if r != rank or width != 1 or i in records[tag]:
                raise ValueError("wrong or duplicate pulse record")
            records[tag][i] = values
    starts = {b * n for b in range(replies)}
    if (set(records["CALIBRATE"]) != starts or
            set(records["PULSES"]) != starts | {i+n-1 for i in starts}):
        raise ValueError("expected pulse brackets on every calendar reply")
    return records


def burst_misses(counters, convert, steps, start, n):
    """Include inter-graph work and exclude both pulse trains and prefill."""
    first = convert(steps[start][1][0])
    last = convert(steps[start+n-1][1][-1])
    full = (counters.at(last) - counters.at(first)) / n
    i, j = (bisect_right(counters.times, t) - 1 for t in (first, last))
    if any(counters.times[k+1] - counters.times[k] > 50000
           for k in range(i, min(j+1, len(counters.times)-1))):
        raise ValueError("counter gap above 50 us")
    a, b = (convert(steps[start+k][1][0]) for k in (1, n-2))
    return (full, *((counters.at(b+d) - counters.at(a+d)) / (n-3) for d in (0, -5000, 5000)))


def read_misses(logs, files, ranks, n, sweeps, *, observe=None, replies=len(ARMS)):
    if len(files) != 4 or len({path.resolve() for path in files}) != 4 or sweeps not in range(1, 5):
        raise ValueError("need distinct counters on four ranks over one to four complete sweeps")
    if replies not in (6, len(ARMS)) or 4*sweeps > replies-2:
        raise ValueError("not enough complete rotations")
    result = defaultdict(list)
    for r, file in enumerate(files):
        with file.open() as src:
            counters = Counters(src)
        marks = clock_markers(logs[r], r, n, replies)
        for b in range(replies-4*sweeps, replies):
            # align_clock uses the second interval [n, 2n) of a pair.
            # Map that interval to this reply, with its own pulse trains.
            lo, hi = b*n, (b+1)*n-1
            data = {(1, "PHASES"): {n: ranks[r][lo][1], 2*n-1: ranks[r][hi][1]},
                    (1, "CALIBRATE"): {n: marks["CALIBRATE"][lo]},
                    (1, "PULSES"): {n: marks["PULSES"][lo], 2*n-1: marks["PULSES"][hi]}}
            convert = align_clock(r, 1, counters, data, n)
            result[b].append(burst_misses(counters, convert, ranks[r], lo, n))
            if observe is not None:
                observe(b, counters, convert, ranks[r], lo, n)
    return {b: tuple(map(mean, zip(*samples))) for b, samples in result.items()}


def describe_misses(samples, names, moved):
    print("L2 read-miss MB per step, averaged over GPUs. Interior deltas include",
          "a ±5 us endpoint shift. Extra/moved measures net traffic change across all readers,",
          "including collateral eviction. It is not a cache hit probability.")
    print("Arm               Full     Interior    Extra     Low    High  Extra/moved   Extra by sweep")
    for arm, name in enumerate(names):
        bursts = [b for b in samples if ARMS[b] == arm]
        full, inner, *_ = map(mean, zip(*(samples[b] for b in bursts)))
        deltas = []
        for b in bursts:
            first = 2 + (b-2)//4*4
            ref = next(j for j in range(first, first+4) if ARMS[j] == 0)
            deltas.append([v-w for v, w in zip(samples[b][1:], samples[ref][1:])])
        values = list(map(mean, zip(*deltas)))
        print(f"{name:<17}{full/1e6:8.2f} {inner/1e6:10.2f} {values[0]/1e6:+8.2f}",
              f"{min(values)/1e6:+7.2f} {max(values)/1e6:+7.2f} {values[0]/moved:+11.2%}",
              *(f"{x[0]/1e6:+8.2f}" for x in deltas))
    print("Protection effect in the early schedule (positive means fewer misses), MB/step")
    for j, delta in enumerate((0, -5, 5), start=1):
        early, protected = (mean(v[j] for b, v in samples.items() if ARMS[b] == arm)
                            for arm in (2, 3))
        print(f"{(early-protected)/1e6:+.3f}", "at", delta, "us")


def interior(path, ranks):
    """Disjoint durations on local clocks, including time to the next graph."""
    n = len(path)
    for k in range(1, n-2):
        shape = path[k][0]
        labels = intervals(*shape)
        labels[434:] = ["DFly"] * (len(labels)-434)
        labels.append("Between")
        for sweep, order in enumerate(ORDER):
            group = {}
            for j, arm in enumerate(order):
                i = (2+4*sweep+j)*n+k
                stages = Counter()
                for rank in ranks:
                    ts = [*rank[i][1], rank[i+1][1][0]]
                    if len(ts) != len(labels)+1 or ts[-1] < ts[-2]:
                        raise ValueError("unexpected graph duration or missing timestamps")
                    for name, a, b in zip(labels, ts, ts[1:]):
                        stages[name] += b-a
                stages["Step"] = sum(stages.values())
                group[arm] = {name: v/(len(ranks)*1e6) for name, v in stages.items()}
            yield shape[1], sweep, group


def describe(path, ranks, replies, names):
    data = list(interior(path, ranks))
    n = len(path)
    print("Mean ms per decode step. Engine and FullGPU include both edges, Interior pairs",
          "graph entry to next graph entry, excluding the first and last graphs.")
    print("Arm                Engine  FullGPU Interior  Interior ms saved over Original by sweep")
    for arm, name in enumerate(names):
        bursts = [b for b in range(2, len(ARMS)) if ARMS[b] == arm]
        engine = mean(replies[b]["engine"]["step_ms"] for b in bursts) / n
        full = mean(complete_ms(ranks, b, n) for b in bursts) / n
        inner = mean(g[arm]["Step"] for _, _, g in data)
        gains = [mean(g[0]["Step"] - g[arm]["Step"] for _, j, g in data if j == sweep)
                 for sweep in range(4)]
        print(f"{name:17} {engine:7.4f} {full:8.4f} {inner:8.4f}",
              *(f"{v:+8.4f}" for v in gains))
    print("Interior step ms saved, grouped by matched target width")
    print("Rows Pairs Change                                Mean   Median Wins")
    strata = defaultdict(list)
    for rows, _, group in data:
        strata[rows].append(group)
    for rows, groups in [("all", [g for _, _, g in data]), *sorted(strata.items())]:
        for a, b in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)):
            savings = [g[a]["Step"] - g[b]["Step"] for g in groups]
            print(f"{rows!s:4} {len(groups):5} {names[a]+' to '+names[b]:35}",
                  f"{mean(savings):+8.4f} {median(savings):+8.4f} {sum(v > 0 for v in savings):4}")
    print("Interior intervals in ms, including concurrent work. Positive deltas mean time saved.")
    print("Interval         Original", *(f"{name:>17}" for name in names[1:]))
    for label in data[0][2][0]:
        values = [mean(g[arm][label] for _, _, g in data) for arm in range(4)]
        print(f"{label:15} {values[0]:9.4f}", *(f"{values[0]-v:+17.4f}" for v in values[1:]))


def analyze(root, reference, counters=None, sampled_sweeps=4):
    graphs, ranks = report(root, reference, ["series.json"], True, check_only=True)
    logs = [last_session(root / f"serve_r{r}.log").splitlines() for r in range(4)]
    plans = set()
    for r, lines in enumerate(logs):
        check_hybrid_counts(lines, r, graphs)
        plans.add(check_markers(lines, r, graphs))
    if len(plans) != 1:
        raise ValueError("ranks disagree on calendar mode or byte counts")
    plan = plans.pop()
    replies = phases(root / "series.json")
    path = check_schedule(graphs, ranks[0], replies)
    names = ("Original", "SameLoop" if plan.control else "CurrentProtected", "Early", "EarlyProtected")
    print(f"Matched {len(replies)} cold replies of {len(path)} steps across four ranks.")
    print(f"175 prefixes of {plan.prefix//1024} KiB, {plan.moved/1e6:.3f} MB moved per step,",
          f"L2 requested {plan.requested} B, observed {plan.reserve} B. Fixed-reader MB by width",
          {rows: size/1e6 for rows, size in plan.payloads})
    describe(path, ranks, replies, names)
    if counters:
        print("PM diagnostic run. Treat the timings as profiled.")
        samples = read_misses(logs, counters, ranks, len(path), sampled_sweeps)
        describe_misses(samples, names, plan.moved)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--counters", type=Path, nargs=4, metavar=("R0", "R1", "R2", "R3"))
    parser.add_argument("--sampled-sweeps", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    if args.sampled_sweeps != 4 and not args.counters:
        parser.error("--sampled-sweeps requires --counters")
    analyze(args.root, args.reference, args.counters, args.sampled_sweeps)


if __name__ == "__main__":
    main()
