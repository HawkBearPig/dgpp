#!/usr/bin/env python3
"""Attribute rank-zero GLM-5.4 single-request decode time from an Nsight SQLite export."""
import argparse
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


def steps(kernels, widths=None):
    """Bracket complete speculative passes between successive commit starts."""
    batch = []
    for kernel in kernels:
        if kernel[2] == "spec_commit_kernel":
            heads = [y for _, _, name, y in batch if name == "exl_logits_slice"]
            # An exact draft head also slices the seven proposal rows
            # before verification. The screened head has no such slice.
            if len(heads) == 2 and heads[0] == 7:
                heads = heads[1:]
            counts = Counter(row[2] for row in batch)
            if widths is not None and batch:
                widths.append(heads[-1] if heads else None)
            if (batch and len(heads) == 1 and heads[0] in (2, 4, 6, 8)
                    and counts["exl3_moe_slot_gate_up_kernel"] == counts["exl3_moe_slot_down_kernel"] == 103
                    and counts["gate_rows"] == counts["blend_rows"] == 2
                    and counts["save_loop_list"] == 7
                    and not counts["exl3_moe_grouped_kernel"]):
                yield heads[0], batch, kernel[0]
            batch = []
        if batch or kernel[2] == "spec_commit_kernel":
            batch.append(kernel)


def partition(batch, stop):
    """Charge each nanosecond once. Split concurrent prefetch from exposed prefetch."""
    events = defaultdict(Counter)
    events[stop]
    for start, end, name, _ in batch:
        events[start][name] += 1
        events[min(end, stop)][name] -= 1
    active = Counter()
    totals = Counter()
    last = batch[0][0]
    for t in sorted(events):
        names = set(+active)
        elapsed = t - last
        if "l2_prefetch_kernel" in names and len(names) > 1:
            names.remove("l2_prefetch_kernel")
        label = "concurrent foreground" if len(names) > 1 else next(iter(names), "gap")
        totals[label] += elapsed
        active.update(events[t])
        last = t
    return totals


def fit(times):
    """Least squares over individual pass times, in milliseconds."""
    rows = [r for r, samples in times.items() for _ in samples]
    avg = mean(rows)
    ms = mean(t for samples in times.values() for t in samples)
    slope = sum((r - avg) * (t - ms) for r, samples in times.items() for t in samples)
    slope /= sum((r - avg) ** 2 for r in rows)
    return ms - slope * avg, slope


def xylo_widths():
    for layer in [*range(3, 54), *range(26, 78)]:
        bits = 1.5 if layer < 14 else 2.5 if layer < 26 else 3.5
        yield bits, 3 if 26 <= layer <= 53 else bits


def xylo_payload(ids, durations=None, by_bits=None):
    """Unique routed code bytes per TP4 rank. Count both visits independently."""
    gate = down = 0
    for visit, ((bits, down_bits), choices) in enumerate(zip(xylo_widths(), ids, strict=True)):
        experts = len(set(choices.flat))
        plane = experts * 6144 * 512 // 8
        gate += plane * 2 * bits
        down += plane * down_bits
        if durations is not None:
            for op, width, copies in (("gate_up", bits, 2), ("down", down_bits, 1)):
                by_bits[op, width].update(code=plane * width * copies, ns=durations[op][visit])
    return gate, down


def align(widths, observed):
    """Reject ambiguous alignments, including repetitive fixed-width traces."""
    matches = [i for i in range(len(observed) - len(widths) + 1)
               if observed[i:i + len(widths)] == widths]
    if len(matches) != 1:
        raise ValueError(f"expected one match for trace widths, found {len(matches)}")
    return matches[0]


def traffic(path, widths, selected, breakdown):
    from glm_loop_predict import read

    observed = [p.rows for p in read(path)]
    offset = align(widths, observed)
    payload = defaultdict(Counter)
    by_bits = defaultdict(Counter)
    for i, p in enumerate(read(path)):
        if i - offset in selected:
            gate, down = xylo_payload(p.ids, selected[i - offset], by_bits)
            payload[p.rows].update(gate_up=gate, down=down)
    print(f"Route offset {offset}, useful routed code GB/s per rank (excludes scales)")
    for r, counts in sorted(payload.items()):
        for op, size in counts.items():
            ns = breakdown[r][f"exl3_moe_slot_{op}_kernel"]
            print(f"{r} rows  {op:7s}  {size / ns:.1f}")

    print("Raw kernel time and useful code GB/s by projection and bit width")
    for (op, width), counts in sorted(by_bits.items()):
        print(f"{op:7s} {width:.1f} bits  {counts['ns'] / 1e6:8.2f} ms  {counts['code'] / counts['ns']:.1f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="nsys export --type sqlite, CUDA graph node tracing")
    parser.add_argument("--xylo-routes", type=Path, help="DGPP_GLM_VERIFY_ROUTES capture from the same run")
    args = parser.parse_args()
    db = sqlite3.connect(args.trace.resolve().as_uri() + "?mode=ro", uri=True)
    kernels = db.execute("""
        SELECT k.start, k.end, s.value, k.gridY
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.shortName
        ORDER BY k.start
    """)
    times = defaultdict(list)
    breakdown = defaultdict(Counter)
    totals = Counter()
    widths = []
    selected = {}
    for rows, batch, stop in steps(kernels, widths):
        if args.xylo_routes:
            selected[len(widths) - 1] = {
                op: [b - a for a, b, name, _ in batch if name == f"exl3_moe_slot_{op}_kernel"]
                for op in ("gate_up", "down")
            }
        times[rows].append((stop - batch[0][0]) / 1e6)
        charges = partition(batch, stop)
        totals.update(charges)
        breakdown[rows].update(charges)
    if not times:
        parser.error("no complete GLM-5.4 verification passes")
    for rows, samples in sorted(times.items()):
        print(f"{rows} rows  {len(samples):4d} passes  mean {mean(samples):.3f} ms")
    if len(times) > 1:
        base, row = fit(times)
        print(f"Profiled base {base:.3f} ms + {row:.3f} ms/row")
    print("Wall time by kernel (overlapping prefetch charged to foreground)")
    print("  Share", *(f"{r:5d}r" for r in sorted(times)), " mean ms/pass by width")
    for name, ns in totals.most_common():
        costs = [breakdown[r][name] / len(times[r]) / 1e6 for r in sorted(times)]
        print(f"{100 * ns / sum(totals.values()):6.2f}%", *(f"{v:6.2f}" for v in costs), name)
    if args.xylo_routes:
        traffic(args.xylo_routes, widths, selected, breakdown)


if __name__ == "__main__":
    main()
