#!/usr/bin/env python3
"""Explain Flash TP3 and TP4 NemoChonk graphs and eager walks from a single-rank Nsight Systems SQLite export.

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
    draft_gathers: tuple[bool, ...] = ()


def decode_shape(kernels):
    # The first norm reads one row per physical token. The GDP convolution
    # grid has one span per slot. The draft can change width at each step.
    conv = [k for k in kernels if k.name == "conv_kernel"]
    routes = [k for k in kernels if k.name == "route_kernel"]
    if len(conv) != 40 or not 36 <= len(routes) <= 40:
        return None
    rows = next((k.x for k in kernels if k.name == "norm_kernel"), 0)
    if not 1 <= rows <= 32 or not 1 <= conv[0].y <= rows:
        return None
    if any((r.x, r.y) != (rows, routes[0].y) for r in routes[:36]):
        return None
    gather = routes[0].y == 2
    return Shape(conv[0].y, rows, tuple(r.x for r in routes[36:]), gather,
                 gather and rows * 5632 < 32 * 5120, tuple(r.y == 2 for r in routes[36:]))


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


def weights(shape, means, short_context=False, world=4, rank=0, raw_tails=False):
    """Read demand on one rank with the deployed lossless decode companions."""
    if world not in (3, 4) or not 0 <= rank < world:
        raise ValueError("expected TP3 or TP4 and a rank in that world")
    h, latent, packed = 5632, 1536, 1.5
    heads, q, inner, width = (14, 2816, 2432, 7552) if world == 3 else (10, 2048, 1792, h)
    vocab_stride = math.ceil(262144 / (128 * world)) * 128
    vocab = min(vocab_stride, 262144 - rank * vocab_stride)
    if raw_tails and world != 3:
        raise ValueError("raw tails option requires TP3")
    # Input projections include the padding. Only the last TP3 rank
    # can trim the loader's zero columns from packed output matrices.
    last = world == 3 and rank == 2
    trim = last and not raw_tails
    gdp_out = 2 if world == 4 or raw_tails else packed
    gdp = h * (heads * (128 + 384 + 192 + 68) * packed + (heads * 64 - 128 * trim) * gdp_out)
    # A short replay still writes the index keys. Any query beyond the
    # dense prefix enables both raw BF16 index projections for the pass.
    index = 0 if short_context else h * (1024 + 8) * 2
    sparse_out = 2 if last and raw_tails else packed
    sparse = h * ((q + 256 + 256 + 128) * packed + (q - 256 * trim) * sparse_out) + index
    # At TP3 the two FFN output widths end in a half step.
    output_bytes = 2 if raw_tails else packed
    dense_ffn = h * (width * packed + (width - 128 * trim) * output_bytes)
    shared = h * (inner * packed + (inner - 128 * trim) * output_bytes)
    # TP3 gathers equally sized slices. The last slice repeats a few
    # columns of its neighbor to keep GEMM and wire alignment.
    gate, down, up = (176, 512, 1888) if world == 3 else (128, 384, 1408)
    def projections(gather_in, gather_out):
        inputs = (gate + down) * h * 2 if gather_in else h * (512 * 2 + latent * packed)
        output = latent * (up * 2 if gather_out else h * packed)
        return inputs + output

    moe = shared + projections(shape.input_gather, shape.output_gather)
    dense = 40 * gdp + 12 * sparse + 4 * dense_ffn + h * vocab * packed + 36 * moe
    # Drafts can use the compact gather even when the target is wide.
    fusion = h * (h if world == 3 and rank == 0 else h // 2) * packed
    for gather in shape.draft_gathers or (world == 4,) * len(shape.drafts):
        dense += fusion + sparse + shared + projections(gather, gather) + h * vocab / 4
    # E2M1 payload and one E8M0 byte per 32 weights for each product.
    expert = 2 * latent * inner * (0.5 + 1 / 32)
    keys = [(shape.slots, shape.rows)] * 36 + [(0, width) for width in shape.drafts]
    routed = expert * sum(means[k] for k in keys) if all(k in means for k in keys) else None
    return dense, routed


def output_gathers(db):
    # Only routed layers consume rank-major outputs. Read the compiled
    # specialization so a change in the width cutoff is visible in the trace.
    if not any(c[1] == "demangledName" for c in db.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")):
        return {}
    counts = collections.defaultdict(collections.Counter)
    for replay, symbol, n in db.execute("""
        SELECT k.correlationId, d.value, COUNT(*)
          FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.shortName
          JOIN StringIds d ON d.id = k.demangledName
         WHERE k.graphNodeId != 0 AND s.value = 'write_kernel'
         GROUP BY k.correlationId, k.demangledName
    """):
        match = re.search(r"\bwrite_kernel<\s*(?:\(bool\)\s*)?(true|false|[01])\s*,", symbol)
        if match:
            counts[replay][match[1] in ("1", "true")] += n
    return {key: c[True] == 36 for key, c in counts.items()
            if c[True] + c[False] == 92 and c[True] in (0, 36)}


def graphs(db):
    # A graph launch shares one CUDA correlation ID across all its streams.
    observed = output_gathers(db)
    rows = db.execute("""
        SELECT k.correlationId, s.value, k.start, k.end, k.gridX, k.gridY
          FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.shortName
         WHERE k.graphNodeId != 0 ORDER BY k.correlationId, k.start
    """)
    for replay, group in itertools.groupby(rows, key=lambda r: r[0]):
        kernels = [Kernel(*r[1:]) for r in group]
        shape = decode_shape(kernels)
        if shape:
            if replay in observed:
                shape = shape._replace(output_gather=observed[replay])
            yield shape, kernels


def eager_walks(db):
    """Report complete eager target walks in capture order, excluding shifted drafts."""
    rows = db.execute("""
        SELECT k.graphNodeId, s.value, k.start, k.end, k.gridX, k.gridY
          FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.shortName
         ORDER BY k.start
    """)
    walk = []
    for graph, *row in itertools.chain(rows, [(True,)]):
        if graph or row[0] == "embed_gather_kernel":
            if walk:
                counts = collections.Counter(k.name for k in walk)
                if counts["recur_kernel"] == 40 and counts["write_kernel"] + counts["transition_kernel"] == 92:
                    yield dict(rows=walk[0].x, start_ns=walk[0].start, **intervals(walk))
            walk = [] if graph else [Kernel(*row)]
        elif walk:
            walk.append(Kernel(*row))


def summarize(db, means, read_gbs, short_context=False, world=4, rank=0, raw_tails=False):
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
        dense, routed = weights(shape, means, short_context, world, rank, raw_tails)
        span = avg["span_ms"]
        ref = (dense + routed) / (read_gbs * 1e6) if routed is not None else None
        yield dict(**shape._asdict(), replays=len(samples), **avg,
                   median_ms=statistics.median(s["span_ms"] for s in samples),
                   dense_gb=dense / 1e9, expert_gb=None if routed is None else routed / 1e9,
                   read_ms=ref, read_fraction=ref / span if ref is not None else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("--world", type=int, choices=[3, 4], default=4)
    parser.add_argument("--rank", type=int, default=0, help="rank whose device was traced")
    parser.add_argument("--raw-tails", action="store_true", help="TP3 before packed half-step support")
    parser.add_argument("--rank-log", type=Path, help="same run, rank zero with DGPP_NEMO_ROUTE_COUNTS=1")
    parser.add_argument("--read-gbs", type=float, required=True, help="measured sustained GB/s on this rank")
    parser.add_argument("--short-context", action="store_true",
                        help="all target and draft queries in the capture stay within 2,048 tokens")
    parser.add_argument("--eager-walks", action="store_true",
                        help="also list eager target walks in time order, including separate prefill tails")
    args = parser.parse_args()
    if not 0 <= args.rank < args.world:
        parser.error("rank must be in the selected world")
    if args.raw_tails and args.world != 3:
        parser.error("--raw-tails requires --world 3")
    if not math.isfinite(args.read_gbs) or args.read_gbs <= 0:
        parser.error("read bandwidth must be positive and finite")
    means = {}
    if args.rank_log:
        with args.rank_log.open(errors="replace") as log:
            means = route_means(log)
        if not means:
            parser.error("rank log contains no route counts")
    with sqlite3.connect(args.sqlite.resolve().as_uri() + "?mode=ro", uri=True) as db:
        rows = list(summarize(db, means, args.read_gbs, args.short_context, args.world, args.rank, args.raw_tails))
        walks = list(eager_walks(db)) if args.eager_walks else []
    if not rows and not walks:
        parser.error("no complete NemoChonk decode graphs found, capture CUDA graphs at node granularity")
    report = dict(world=args.world, rank=args.rank, raw_tails=args.raw_tails,
                  read_gbs=args.read_gbs, short_context=args.short_context, graphs=rows)
    if args.eager_walks:
        report["eager_walks"] = walks
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
