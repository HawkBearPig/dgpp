#!/usr/bin/env python3
"""Explain TP4 NemoChonk decode graphs from a single-rank Nsight Systems SQLite export.

Times describe device execution, never request throughput. The read model counts
matrix payload once per use. It excludes cache effects, activation and state I/O,
sparse rescores, and BF12 exceptions. It is a bandwidth comparison, not a bound
on application performance. See docs/nemochonk_plan.md for collection details.
"""
import argparse
import collections
import itertools
import json
import math
import re
import sqlite3
import statistics
from pathlib import Path
from typing import NamedTuple


class Kernel(NamedTuple):
    name: str
    start: int
    end: int
    x: int
    y: int


class Shape(NamedTuple):
    slots: int
    rows: int
    drafts: tuple[int, ...]
    input_gather: bool
    output_gather: bool


def decode_shape(kernels):
    # The first norm reads one row per physical token. The GDP convolution
    # grid has one span per slot. The draft can change width at each step.
    conv = [k for k in kernels if k.name == "conv_kernel"]
    routes = [k for k in kernels if k.name == "route_kernel"]
    if len(conv) != 40 or not 36 <= len(routes) <= 39:
        return None
    rows = next((k.x for k in kernels if k.name == "norm_kernel"), 0)
    if not 1 <= rows <= 32 or not 1 <= conv[0].y <= rows:
        return None
    if any((r.x, r.y) != (rows, routes[0].y) for r in routes[:36]):
        return None
    gather = routes[0].y == 2
    return Shape(conv[0].y, rows, tuple(r.x for r in routes[36:]), gather, gather and rows * 5632 < 32 * 5120)


def intervals(kernels):
    """Partition elapsed time without double-counting concurrent GPU streams."""
    events = []
    for k in kernels:
        kind = 1 if k.name.startswith("bus_") else 2 if k.name == "l2_prefetch_kernel" else 0
        events.extend(((k.start, kind, 1), (k.end, kind, -1)))
    active = [0, 0, 0]
    bins = [0] * 8
    last = min(k.start for k in kernels)
    for t, kind, change in sorted(events):
        mask = bool(active[0]) + 2 * bool(active[1]) + 4 * bool(active[2])
        bins[mask] += t - last
        active[kind] += change
        last = t
    return dict(span_ms=sum(bins) / 1e6, gap_ms=bins[0] / 1e6,
                bus_alone_ms=bins[2] / 1e6, bus_prefetch_only_ms=bins[6] / 1e6,
                bus_compute_ms=(bins[3] + bins[7]) / 1e6)


def route_means(lines):
    sums = collections.defaultdict(collections.Counter)
    for line in lines:
        match = re.search(r"NemoChonk routes slots=(\d+) rows=(\d+) calls=(\d+) experts=(\d+)", line)
        if match:
            slots, rows, calls, experts = map(int, match.groups())
            if not calls or experts > calls * rows * 10:
                raise ValueError("invalid expert count")
            sums[slots, rows].update(calls=calls, experts=experts)
    return {k: v["experts"] / v["calls"] for k, v in sums.items()}


def weights(shape, means, short_context=False):
    """Read demand on one rank with the deployed lossless decode companions."""
    h, latent, inner, vocab = 5632, 1536, 1792, 65536
    packed = 1.5
    # GDP Q/K/V and gate with coefficients, plus a BF16 K=640 output.
    gdp = h * ((128 + 384 + 192 + 68) * 10 * packed + 640 * 2)
    # A short replay still writes the index keys. Any query beyond the
    # dense prefix enables both raw BF16 index projections for the pass.
    index = 0 if short_context else h * (1024 + 8) * 2
    sparse = h * (2048 + 256 + 256 + 128 + 2048) * packed + index
    dense_ffn = 2 * h * h * packed
    shared = 2 * h * inner * packed
    quarter = (512 + 2 * latent) * h * 2 / 4
    inputs = (512 + latent) * h * 2 / 4 if shape.input_gather else h * (512 * 2 + latent * packed)
    output = h * latent * (2 / 4 if shape.output_gather else packed)
    dense = 40 * gdp + 12 * sparse + 4 * dense_ffn + h * vocab * packed + 36 * (shared + inputs + output)
    # Per draft, fusion, sparse mixer, FFN and two-bit vocabulary screen.
    dense += len(shape.drafts) * (h * h / 2 * packed + sparse + shared + quarter + h * vocab / 4)
    # E2M1 payload and one E8M0 byte per 32 weights for each product.
    expert = 2 * latent * inner * (0.5 + 1 / 32)
    keys = [(shape.slots, shape.rows)] * 36 + [(0, width) for width in shape.drafts]
    routed = expert * sum(means[k] for k in keys) if all(k in means for k in keys) else None
    return dense, routed


def graphs(db):
    # A graph launch shares one CUDA correlation ID across all its streams.
    rows = db.execute("""
        SELECT k.correlationId, s.value, k.start, k.end, k.gridX, k.gridY
          FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.shortName
         WHERE k.graphNodeId != 0 ORDER BY k.correlationId, k.start
    """)
    for _, group in itertools.groupby(rows, key=lambda r: r[0]):
        kernels = [Kernel(*r[1:]) for r in group]
        shape = decode_shape(kernels)
        if shape:
            yield shape, kernels


def summarize(db, means, read_gbs, short_context=False):
    groups = collections.defaultdict(list)
    for shape, kernels in graphs(db):
        times = intervals(kernels)
        # Individual kernel sums can overlap. Keep these separate from
        # interval accounting and from the end-to-end graph duration.
        for group, prefix in (("expert", "moe_grouped_a8w4"), ("dense", "mma_gemv"), ("screen", "head_screen")):
            times[group + "_sum_ms"] = sum(k.end - k.start for k in kernels if k.name.startswith(prefix)) / 1e6
        groups[shape].append(times)
    for shape, samples in sorted(groups.items()):
        avg = {name: statistics.mean(s[name] for s in samples) for name in samples[0]}
        dense, routed = weights(shape, means, short_context)
        span = avg["span_ms"]
        ref = (dense + routed) / (read_gbs * 1e6) if routed is not None else None
        yield dict(**shape._asdict(), replays=len(samples), **avg,
                   median_ms=statistics.median(s["span_ms"] for s in samples),
                   dense_gb=dense / 1e9, expert_gb=None if routed is None else routed / 1e9,
                   read_ms=ref, read_fraction=ref / span if ref is not None else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("--rank-log", type=Path, help="same run, rank zero with DGPP_NEMO_ROUTE_COUNTS=1")
    parser.add_argument("--read-gbs", type=float, required=True, help="measured sustained GB/s on this rank")
    parser.add_argument("--short-context", action="store_true",
                        help="all target and draft queries in the capture stay within 2,048 tokens")
    args = parser.parse_args()
    if not math.isfinite(args.read_gbs) or args.read_gbs <= 0:
        parser.error("read bandwidth must be positive and finite")
    means = {}
    if args.rank_log:
        with args.rank_log.open(errors="replace") as log:
            means = route_means(log)
        if not means:
            parser.error("rank log contains no route counts")
    with sqlite3.connect(args.sqlite.resolve().as_uri() + "?mode=ro", uri=True) as db:
        rows = list(summarize(db, means, args.read_gbs, args.short_context))
    if not rows:
        parser.error("no complete NemoChonk decode graphs found, capture CUDA graphs at node granularity")
    print(json.dumps(dict(read_gbs=args.read_gbs, short_context=args.short_context, graphs=rows), indent=2))


if __name__ == "__main__":
    main()
