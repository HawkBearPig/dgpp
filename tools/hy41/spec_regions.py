#!/usr/bin/env python3
"""Compare the complete TP4 step to the read reference in disjoint regions.

Combine an audited matrix inventory, an unsampled run and a pulse-calibrated
counter run. Keep both edge steps. Never split an ordinary inter-expert
interval at a transfer, since work can cross those boundaries.
"""

import argparse
from collections import Counter
from math import isclose, isfinite
from pathlib import Path

from phase_report import Counters, align_clock
from replay_report import last_session
from spec_counters import calibration, complete_burst, unprofiled
from spec_interval import identity
from spec_report import intervals, phases, same_scalar_work
from spec_stream import amounts, load
from spec_wire import wire_times


def regions(names):
    """Yield half-open ranges of clock intervals, including the final verifier."""
    cuts = [i for i, name in enumerate(names) if name == "Experts"]
    if (len(names) != 479 or len(cuts) != 41 or any(i % 2 for i in cuts)
            or cuts[-1] >= 432 or names[433:435] != ["Verifier", "Stage"]
            or names[466:468] != ["DraftHead", "CorrGather"]):
        raise ValueError("unexpected target or draft layout")
    prev = 0
    for j, cut in enumerate(cuts):
        if not j:
            name = "Opening"
        elif cut - prev == 13:
            name = "Seven exchanges"
        elif cut - prev == 9:
            attention = [v for v in names[prev:cut] if v in ("Sliding", "Indexed")]
            if len(attention) != 1:
                raise ValueError("ambiguous attention block")
            name = "Five " + attention[0].lower()
        else:
            raise ValueError("unexpected expert spacing")
        yield name, prev, cut
        yield "Experts", cut, cut+1
        prev = cut+1
    yield "Target close", prev, 434
    yield "Draft to head", 434, 467
    yield "Corrections", 467, 479


def plan(path, entries):
    schedule, payload = [], Counter()
    for (shape, _, _), entry in zip(path, entries, strict=True):
        names = intervals(*shape)
        fixed, routed = amounts(entry)
        if (shape[0] != 1 or shape[1] != entry[0][0] or
                any(bool(size) != (names[2*j] == "Experts") for j, size in enumerate(routed))):
            raise ValueError("incompatible expert release or row count")
        groups = list(regions(names))
        schedule.append(groups)
        # Matrix bin m starts at interval 2*m. Odd intervals only mark
        # exchanges, which can carry traffic from nearby matrix readers.
        for key, a, b in groups:
            for j in range((a+1)//2, (b+1)//2):
                payload[key] += fixed[j] + routed[j]
    return schedule, payload


def partition(schedule, rows, counters, convert):
    """Sum plain ns, sampled ns and bytes at nominal and shifted boundaries."""
    n = len(schedule)
    totals = [Counter() for _ in range(5)]
    expected = complete_burst(rows, n, counters, convert)
    first, last = convert(rows[n][0]), convert(rows[2*n-1][-1])
    previous = None
    for k, groups in enumerate(schedule):
        for key, a, b in groups + ([("Gaps", 479, 480)] if k+1 < n else []):
            start = rows[k][a], rows[n+k][a]
            end = (rows[k][b], rows[n+k][b]) if b < 480 else (rows[k+1][0], rows[n+k+1][0])
            if (previous and start != previous) or any(y < x for x, y in zip(start, end)):
                raise ValueError("overlapping or missing interval")
            previous = end
            for total, x, y in zip(totals[:2], start, end):
                total[key] += y-x
            x, y = convert(start[1]), convert(end[1])
            for total, shift in zip(totals[2:], (0, -5000, 5000)):
                # Keep the full burst endpoints fixed so every alignment
                # assigns exactly the measured traffic once.
                low = first if x == first else min(last, max(first, x+shift))
                high = last if y == last else min(last, max(first, y+shift))
                total[key] += counters.at(high) - counters.at(low)
    for total, value in zip(totals, (*expected, expected[2], expected[2]), strict=True):
        if not isclose(sum(total.values()), value, rel_tol=1e-10, abs_tol=.01):
            raise ValueError("full burst does not reconcile")
    return totals


def replay_partition(groups, cuts, total):
    """Apply the same inter-expert cuts on a shadow graph with saved senders."""
    keys = [name for name, _, _ in groups]
    if len(cuts) != 41 or keys[1:82:2] != ["Experts"]*41:
        raise ValueError("incomplete replayed expert ranges")
    result = Counter()
    prev = 0
    for j, (a, b) in enumerate(cuts):
        if not prev <= a < b <= total:
            raise ValueError("unbounded or overlapping replay ranges")
        result[keys[2*j]] += a-prev
        result["Experts"] += b-a
        prev = b
    result["Tail"] = total-prev
    if sum(result.values()) != total:
        raise ValueError("incomplete replay span")
    return result


def shadow(wire, schedule, threads):
    n = len(schedule)
    totals = [Counter() for _ in range(3)]
    for r in range(4):
        log = last_session(wire / f"serve_r{r}.log").splitlines()
        layout, rows = wire_times(log, r, n)
        resources = [tuple(map(int, v.split()[1:])) for v in log if v.startswith("WIRE_RESOURCES ")]
        if (sorted(resources) != [(r, g, threads, 122, 0, 0) for g in range(4)] or
                any(v[1:] != (192, 40, threads, 235, 83, 235, 305) for v in layout.values())
                or len(rows) != 4*n):
            raise ValueError("different replay plan or resources")
        for i, row in enumerate(rows):
            for out, record in zip(totals, row[1:], strict=True):
                out.update(replay_partition(schedule[i % n], record[-1], record[0]))
    return [Counter({k: v/(16*n) for k, v in t.items()}) for t in totals]


def compare_shadow(wire, compact, release, replay, entries, schedule, plain, payload, rate):
    if identity(wire) != identity(compact):
        raise ValueError("replay executables differ")
    other, inventory, _ = load(compact, release, wire=True)
    if not same_scalar_work(replay, other) or inventory != entries:
        raise ValueError("different matrix operands, routes or speculative work")
    wide = shadow(wire, schedule, 512)
    small = shadow(compact, schedule, 256)
    n = len(schedule)
    print("Per GPU ms/step. Replay columns use saved senders and checksums.")
    print("Region             Live  Cap512  Cap256 Next256 Gate256  Matrix/ref")
    for key in wide[0]:
        parts = ("Target close", "Draft to head", "Corrections") if key == "Tail" else (key,)
        real = sum(plain[k] for k in parts)/(4*n)
        reader = sum(payload[k] for k in parts)/(rate*n)
        print(f"{key:16}", *(f"{v/1e6:7.4f}" for v in
                              (real, wide[2][key], small[2][key], small[1][key], small[0][key])),
              f"{reader/1e6:11.4f}")


def analyze(root, wire, release, files, rate, compact=None):
    if not isfinite(rate) or rate <= 0 or len({p.resolve() for p in files}) != 4:
        raise ValueError("need a positive per-GPU rate and four distinct PM files")
    if not identity(root) or not identity(wire):
        raise ValueError("missing process snapshots")
    ref, = phases(release / "free1.json")
    work, ranks = unprofiled(root, ref)
    replay, entries, _ = load(wire, release, wire=True)
    if not same_scalar_work(work, replay):
        raise ValueError("different reply, cursor path or speculative work")
    schedule, payload = plan(work[1], entries)
    n = len(schedule)
    totals = [Counter() for _ in range(5)]
    for rank, path in enumerate(files):
        lines = last_session(root / f"serve_r{rank}.log").splitlines()
        data = calibration(lines, rank, ranks[rank], n)
        with path.open() as f:
            counters = Counters(f)
        convert = align_clock(rank, 1, counters, data, n)
        part = partition(schedule, data[1, "PHASES"], counters, convert)
        for total, samples in zip(totals, part, strict=True):
            total.update(samples)
        del counters
    print(f"Per GPU over all {n} steps at {rate:g} GB/s. Signed gap in ms at fixed volume.")
    print("Region           Plain_ms    PM_ms Matrix_GB  Miss_GB Matrix_gap  Miss_gap   -5us    +5us")
    for total in [payload, *totals]:
        total["Total"] = sum(total.values())
    for key in totals[0]:
        plain, pm, misses, left, right = (c[key]/(4*n) for c in totals)
        size = payload[key]/n
        gaps = [(plain - amount/rate)/1e6 for amount in (size, misses, left, right)]
        print(f"{key:16} {plain/1e6:8.4f} {pm/1e6:8.4f} {size/1e9:9.5f} {misses/1e9:8.5f}",
              f"{gaps[0]:10.4f} {gaps[1]:9.4f} {gaps[2]:7.4f} {gaps[3]:7.4f}")

    if compact:
        compare_shadow(wire, compact, release, replay, entries, schedule, totals[0], payload, rate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("wire", type=Path)
    parser.add_argument("release", type=Path)
    parser.add_argument("counters", type=Path, nargs=4, help="PM samples in rank order")
    parser.add_argument("--stream-gbps", type=float, required=True)
    parser.add_argument("--compact", type=Path, help="paired 256-thread replay with deadlines")
    args = parser.parse_args()
    analyze(args.log, args.wire, args.release, args.counters, args.stream_gbps, args.compact)
