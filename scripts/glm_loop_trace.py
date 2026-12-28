#!/usr/bin/env python3
"""Summarize a rank-zero GLM-5.4 Nsight Systems CUDA node trace.

Use nsys export --type sqlite first. A step is bracketed by consecutive
second-visit table builds. Keep only uninterrupted single-row decode
windows with the expected layer, selection, gate and blend counts.
Kernel overlap is a timing observation, not a DRAM traffic counter.
"""
import argparse
import sqlite3
import statistics
from collections import Counter
from pathlib import Path


def weight_bytes(split=False, output_bits=8):
    """One TP4 row, one read per active matrix per visit, checkpoint BF16 mode.

    Count KV-B once even though absorb and value expansion consume different
    portions of the same slab. Exclude activations, KV history, norm vectors,
    embedding lookup and any extra transactions due to tiling or prefetch.
    """
    hidden, visits, routed = 6144, 106, 103
    inter, dense = 2048 // 4, 12288 // 4
    qkv = (2048 + 512 + 64) * hidden
    q_b, out = 4096 * 2048, hidden * 4096
    if split:
        qkv //= 4
    expert = 3 * hidden * inter // 2 + 2 * (hidden + 2 * inter + inter + hidden)
    return {
        "QKV-A and Q-B": visits * (qkv + q_b) * 130 // 128,
        "output projection": visits * out * (output_bits * 16 + 2) // 128,
        "dense and shared MLPs": (3 * dense + routed * inter) * 3 * hidden * 130 // 128,
        "EXL3 top eight": routed * 8 * expert,
        "routers": routed * 256 * hidden * 2,
        "KV-B": visits * 16 * (192 + 256) * 512 * 2,
        "indexers": 21 * (4096 * 2048 + (128 + 32) * hidden) * 2,
        "head": (154880 // 4) * hidden * 2,
    }


def duration(intervals):
    total = end = 0
    for start, stop in intervals:
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return total


def summarize(rows):
    counts = Counter()
    spans = {"prefetch": [], "other": []}
    for start, end, name, grid in rows:
        group = "prefetch" if "l2_prefetch" in name else "other"
        spans[group].append((start, end))
        # One warp per output row, four warps per CTA. Only QKV-A
        # has 2048 + 512 + 64 = 2624 output rows in this TP4 walk.
        if "project<1" in name.replace("(int)", "") and grid in (164, 656):
            counts["qkv"] += 1
        for key in ("gate_rows", "blend_rows", "save_loop_list"):
            if key in name:
                counts[key] += 1
    if counts != dict(qkv=106, gate_rows=2, blend_rows=2, save_loop_list=7):
        return None
    prefetch = duration(spans["prefetch"])
    other = duration(spans["other"])
    busy = duration((a, b) for a, b, *_ in rows)
    return dict(prefetch=prefetch, overlapping=other + prefetch - busy,
                exposed=busy - other, busy=busy)


def windows(db, max_ms):
    sql = """SELECT k.start, k.end, s.value, k.gridX
             FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName
             ORDER BY k.start"""
    rows = []
    for row in db.execute(sql):
        if "extend_tables" in row[2]:
            if rows:
                elapsed = row[0] - rows[0][0]
                if elapsed <= max_ms * 1e6:
                    result = summarize(rows)
                    if result:
                        yield dict(window=elapsed, **result)
            rows = [row]
        elif rows:
            rows.append(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", action="store_true", help="quarter-sharded QKV-A")
    parser.add_argument("--output-bits", type=int, default=8, choices=(4, 5, 6, 8))
    parser.add_argument("--weights", action="store_true", help="print TP4 weight budget only")
    parser.add_argument("sqlite", type=Path, nargs="?")
    parser.add_argument("--max-ms", type=float, default=300)
    args = parser.parse_args()
    if args.weights:
        weights = weight_bytes(args.split, args.output_bits)
        for key, value in weights.items():
            print(f"{key:25s} {value / 2**30:6.3f} GiB")
        total = sum(weights.values())
        print(f"TP4 active weights per rank {total / 2**30:.3f} GiB per single-row step")
        print(f"At 30 steps/s, {30 * total / 1e9:.1f} GB/s of logical weight reads")
        raise SystemExit(0)
    if not args.sqlite:
        parser.error("provide a SQLite trace or --weights")
    with sqlite3.connect(args.sqlite.resolve().as_uri() + "?mode=ro", uri=True) as db:
        results = list(windows(db, args.max_ms))
    if not results:
        raise SystemExit("No complete single-row direct-projection steps")
    print(f"{len(results)} complete steps, median milliseconds")
    for key in results[0]:
        print(f"{key:15s} {statistics.median(r[key] for r in results) / 1e6:.4f}")
