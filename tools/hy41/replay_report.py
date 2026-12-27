#!/usr/bin/env python3
"""Summarize device-time diagnostics from hy41_graph_replay on four ranks."""

import argparse
import hashlib
import json
import mmap
from pathlib import Path
from statistics import mean, median


PACKED_TILE_BYTES = 3 * 1536 * 384 * 3 // 2


def last_session(log):
    # Peer launchers may append a new process log to the last one.
    # Seek backwards in the mapping. Older sessions can occupy gigabytes.
    prefix = b"INFO  model "
    models = (b"tencent/Hy4.1-flash", b"RadixArk/Hy4.1-flash-NVFP4")
    with log.open("rb") as stream:
        if not stream.seek(0, 2):
            return ""
        with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
            offset, end = 0, len(data)
            while (end := data.rfind(prefix, 0, end)) >= 0:
                start = end + len(prefix)
                name = next((m for m in models if data[start:start+len(m)] == m), None)
                if name:
                    offset = start + len(name)
                    break
            tail = data[offset:]
    return tail.decode().replace("\r\n", "\n").replace("\r", "\n")


def read_rank(root, rank):
    log = last_session(root / f"serve_r{rank}.log")
    records = {}
    for line in log.splitlines():
        if not line.startswith("HY41_REPLAY "):
            continue
        if line.startswith("HY41_REPLAY design "):
            continue
        parts = line.split()
        if len(parts) != 14 or parts[1] != "result":
            raise ValueError(f"incomplete or failed diagnostic on rank {rank}: {line}")
        owner, rows, call, recorded, errors = map(int, parts[2:7])
        tiles = int(parts[-1])
        if (owner != rank or rows not in (1, 8) or call < 0 or errors
                or recorded != int(call % 4 in (1, 2))
                or not 41 * 16 * recorded <= tiles <= 41 * 16 * rows * recorded):
            raise ValueError(f"invalid result on rank {rank}: {line}")
        sample = tuple(map(float, parts[7:-1]))
        if not all(0 < v < 30000 for v in (sample if recorded else sample[:1])):
            raise ValueError(f"invalid device timing on rank {rank}: {line}")
        records.setdefault(rows, []).append((call, tiles, sample))
    if not records:
        raise ValueError(f"no measured passes on rank {rank}")
    return records


def read_weights(root, rank, records):
    """Associate optional full-payload measurements with the same verified launches."""
    result = {}
    for line in last_session(root / f"serve_r{rank}.log").splitlines():
        if not line.startswith("HY41_WEIGHTS "):
            continue
        _, owner, width, call, size, *times = line.split()
        elapsed = tuple(map(float, times))
        if (int(owner) != rank or len(elapsed) != 6 or int(size) <= 0
                or not all(0 < t < 30000 for t in elapsed)):
            raise ValueError(f"invalid weight scan on rank {rank}")
        result.setdefault(int(width), []).append((int(call), int(size), elapsed))
    if result:
        if records.keys() != result.keys():
            raise ValueError("incomplete weight scan")
        for rows, entries in records.items():
            expected = [call for call, tiles, _ in entries if tiles]
            if expected != [call for call, _, _ in result[rows]]:
                raise ValueError("weight scan calls differ from validation")
            if len({size for _, size, _ in result[rows]}) != 1:
                raise ValueError("fixed matrix inventory changed between calls")
    return result


def signature(phase):
    engine = phase["engine"]
    requests = phase["requests"]
    if (not requests or engine["prompt_tokens_computed"] != engine["prompt_tokens"]
            or any(r["status"] != 200 or r["usage"]["prompt_tokens_details"]["cached_tokens"]
                   for r in requests)):
        raise ValueError("expected successful cold requests")
    replies = sorted((r["prompt_sha256"], r["usage"]["prompt_tokens"],
                      r["usage"]["completion_tokens"], r["text"]) for r in requests)
    return (engine["decode_steps"], engine["decode_tokens"], engine["decode_rows"],
            engine["prompt_tokens"], replies)


def compare_positions(ranks, weights, measured, control):
    """Average the median for each token position, keeping prompt mix fixed."""
    phases = json.loads(measured.read_text())["phases"]
    reference, = json.loads(control.read_text())["phases"]
    shape = signature(reference)
    if len(phases) != 8 or any(signature(p) != shape for p in phases):
        raise ValueError("expected eight runs identical to the cold control")
    steps = shape[0]
    rows = len(reference["requests"])
    if not steps or shape[1] != steps * rows or shape[2] != steps * rows:
        raise ValueError("need a fixed-width, non-speculative control")
    print(f"Matched {steps} positions at {rows} rows over eight repetitions")
    print("Rows Rank PackedGB  Control    Local NoExperts ReadOnly  ProductGB/s  ReadGB/s")
    for rank, records in enumerate(ranks):
        data = records[rows]
        if len(data) != 8 * steps:
            raise ValueError(f"unexpected number of launches on rank {rank}")
        points = []
        for pos in range(steps):
            samples = data[pos::steps]
            tiles = [t for _, t, _ in samples if t]
            normal = [s[0] for i, t, s in samples if not t and i > 0]
            if len(tiles) != 4 or len(set(tiles)) != 1 or not normal:
                raise ValueError(f"unbalanced calls or different tile counts at position {pos}")
            values = [s for _, t, s in samples if t]
            points.append((tiles[0] * PACKED_TILE_BYTES / 1e9, median(normal),
                           *(median(s[j] for s in values) for j in (2, 4, 5))))
        gb, full, local, empty, read = map(mean, zip(*points))
        if min(local, read) <= empty:
            raise ValueError("nonpositive incremental product or read time")
        print(f"{rows:4} {rank:4} {gb:8.4f} {full:8.3f} {local:8.3f} {empty:9.3f} {read:8.3f}"
              f" {1000 * gb / (local - empty):12.2f} {1000 * gb / (read - empty):9.2f}")
    if weights[0]:
        print("Same matrix payload per pass. Times in ms. Flat rate in decimal GB/s.")
        print("Rows Rank MatrixGB     Flat    Layer   Serial   Shaped Prefetch     Bare FlatGB/s")
        for rank, scans in enumerate(weights):
            data = ranks[rank][rows]
            iterator = iter(scans[rows])
            aligned = [next(iterator) if tiles else None for _, tiles, _ in data]
            times = []
            for pos in range(steps):
                group = [x[2] for x in aligned[pos::steps] if x]
                times.append([median(series) for series in zip(*group)])
            values = list(map(mean, zip(*times)))
            fixed = scans[rows][0][1] / 1e9
            packed = mean(t for _, t, _ in data if t) * PACKED_TILE_BYTES / 1e9
            total = fixed + packed
            print(f"{rows:4} {rank:4} {total:8.4f}", " ".join(f"{v:8.3f}" for v in values),
                  f"{1000 * total / values[0]:8.2f}")


def summarize(root, pairs=()):
    streams = [(root / f"serve_rank{r}.ops").read_bytes() for r in range(4)]
    if not streams[0] or any(stream != streams[0] for stream in streams[1:]):
        raise ValueError("missing or different operation streams")
    ranks = [read_rank(root, r) for r in range(4)]
    weights = [read_weights(root, r, records) for r, records in enumerate(ranks)]
    inventories = [{w: [item[:2] for item in data] for w, data in scans.items()}
                   for scans in weights]
    if any(v != inventories[0] for v in inventories[1:]):
        raise ValueError("rank weight scans differ")
    shapes = [{rows: [(i, on) for i, on, _ in entries] for rows, entries in rank.items()}
              for rank in ranks]
    if any(shape != shapes[0] for shape in shapes[1:]):
        raise ValueError("rank replay sequences differ")
    print("Operation stream SHA-256", hashlib.sha256(streams[0]).hexdigest())
    print("Median GPU time in ms. Control includes the sampler. Replays end before sampling.")
    print("Packed GB/s uses total tile bytes divided by the paired ReadOnly minus NoExperts time.")
    print("Rows Rank Checked  Control   Record    Check    Local NoPrefetch NoExperts ReadOnly "
          "ProductGap PackedGB/s")
    for rows in sorted(ranks[0]):
        for rank, records in enumerate(ranks):
            # Exclude the first use of each captured parity from the control.
            control = [s[0] for call, on, s in records[rows] if not on and call > 0]
            replay = [s for _, on, s in records[rows] if on]
            if not control or not replay:
                raise ValueError(f"need more steps for {rows} rows")
            payload = sum(tiles for _, tiles, _ in records[rows]) * PACKED_TILE_BYTES
            elapsed = sum(s[5] - s[4] for s in replay)
            if elapsed <= 0:
                raise ValueError("nonpositive incremental read time")
            values = [median(control)] + [median(items) for items in zip(*replay)]
            delta = median(s[2] - s[5] for s in replay)
            print(f"{rows:4} {rank:4} {len(replay):7}", " ".join(f"{v:8.3f}" for v in values),
                  f"{delta:9.3f} {payload / elapsed / 1e6:10.2f}")
    for measured, control in pairs:
        compare_positions(ranks, weights, measured, control)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log_dir", type=Path)
    parser.add_argument("--matched", action="append", nargs=2, type=Path, default=[],
                        metavar=("EIGHT_REPLAYS", "CONTROL"),
                        help="compare timed_load JSON from eight repeats and one normal run")
    args = parser.parse_args()
    summarize(args.log_dir, args.matched)
