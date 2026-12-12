#!/usr/bin/env python3
"""Compare detailed flag observations, always subtracting on the local GPU clock."""
import argparse
import collections
import csv
from contextlib import ExitStack
import itertools
from pathlib import Path


KEYS = "gen window variant node op elems part".split()
FIELDS = KEYS + ["start_ns", "stage_ns", "done_ns"]


def summarize(directory, world):
    """Stream the rank files in lockstep. Ignore zero (untransmitted) flag slots."""
    totals = collections.defaultdict(collections.Counter)
    with ExitStack() as files:
        streams = []
        for rank in range(world):
            f = files.enter_context((directory / f"serve_rank{rank}.flags.tsv").open())
            reader = csv.DictReader(f, delimiter="\t")
            if not reader.fieldnames or reader.fieldnames[:len(FIELDS)] != FIELDS:
                raise ValueError(f"rank {rank} has no flag trace header")
            streams.append(reader)
        lanes = (len(streams[0].fieldnames) - len(FIELDS)) // (world - 1)
        for rank, reader in enumerate(streams):
            expected = [f"peer{p}_lane{l}_ns" for p in range(world) if p != rank for l in range(lanes)]
            if lanes not in (1, 2) or reader.fieldnames[len(FIELDS):] != expected:
                raise ValueError(f"rank {rank} has an inconsistent peer/rail layout")
        last_gen, last_part = -1, -1
        for rows in itertools.zip_longest(*streams):
            if any(r is None or None in r or None in r.values() for r in rows):
                raise ValueError("truncated or mismatched rank traces")
            head = rows[0]
            if any(any(r[k] != head[k] for k in KEYS) for r in rows[1:]):
                raise ValueError(f"ranks disagree at generation {head['gen']}")
            gen, part = int(head["gen"]), int(head["part"])
            if gen < last_gen or part != (last_part + 1 if gen == last_gen else 0):
                raise ValueError(f"unexpected generation or part at {gen}/{part}")
            if part == 0:
                last_observed = [0] * world
                markers = []
            for rank, row in enumerate(rows):
                start, stage, done = (int(row[k]) for k in FIELDS[-3:])
                stamps = [int(row[k]) for k in streams[rank].fieldnames[len(FIELDS):] if row[k] != "0"]
                if not 0 < start <= stage <= done or any(t < start or t > done for t in stamps):
                    raise ValueError(f"invalid timestamps at rank {rank} generation {gen}")
                marker = (start, stage, done, *(row[k] for k in KEYS[:-1]))
                if part == 0:
                    markers.append(marker)
                elif markers[rank] != marker:
                    raise ValueError(f"generation metadata changed across parts at {gen}")
                bucket = totals[rank, row["op"]]
                bucket["parts"] += 1
                if len(stamps) > 1:
                    bucket["spread_ns"] += max(stamps) - min(stamps)
                    bucket["comparable"] += 1
                # Count staging and completion once per generation. As
                # later parts arrive, move time from the tail into the
                # interval before the last observed flag.
                if part == 0:
                    bucket["generations"] += 1
                    bucket["stage_ns"] += stage - start
                    bucket["tail_ns"] += done - stage
                    last_observed[rank] = stage
                last = max(stamps + [last_observed[rank]])
                bucket["wait_ns"] += last - last_observed[rank]
                bucket["tail_ns"] -= last - last_observed[rank]
                last_observed[rank] = last
            last_gen, last_part = gen, part
    if not totals:
        raise ValueError("no flag observations")
    return totals


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--world", type=int, choices=(2, 4), required=True)
    args = ap.parse_args()
    try:
        totals = summarize(args.directory, args.world)
    except (ValueError, OSError) as exc:
        ap.error(str(exc))
    print("Mean microseconds per generation, spread per part with at least two active flags")
    print("rank  operation   gens     stage   to last flag   remaining   flag spread")
    for (rank, op), t in sorted(totals.items()):
        n = t["generations"]
        spread = f"{t['spread_ns'] / (1000 * t['comparable']):.2f}" if t["comparable"] else "n/a"
        print(f"{rank:4}  {op:9} {n:6} {t['stage_ns'] / (1000 * n):9.2f} "
              f"{t['wait_ns'] / (1000 * n):14.2f} {t['tail_ns'] / (1000 * n):11.2f} {spread:>13}")


if __name__ == "__main__":
    main()
