#!/usr/bin/env python3
"""Compare TP4 Hy4.1 graph sizes at the verification widths actually replayed."""

import argparse
from pathlib import Path
import re

from replay_report import last_session


def parse(log, rank):
    """The scheduler reports draft rows in addition to one row per slot."""
    kernels = {}
    graphs = {}
    summary = []
    for line in log.splitlines():
        if f"rank {rank}: " not in line:
            continue
        if m := re.search(r"graph variant (\d+) shape: (\d+) nodes, \d+ edges: kernel (\d+)", line):
            variant, nodes, count = map(int, m.groups())
            if nodes != count or variant in kernels or not count:
                raise ValueError(f"unexpected graph on rank {rank} in {line}")
            kernels[variant] = count
        if m := re.search(r"graph IDs (\d+(?:/\d+)?) captured for (\d+) slots and (\d+) verify rows", line):
            ids, slots, extra = m.groups()
            key = int(slots), int(extra)
            values = {kernels.get(int(i)) for i in ids.split("/")}
            if key in graphs or len(values) != 1 or None in values:
                raise ValueError(f"missing or inconsistent capture on rank {rank} in {line}")
            graphs[key] = values.pop()
        if "per-request verify depth summary" in line:
            summary.append(line)
    if len(summary) != 1 or not graphs:
        raise ValueError(f"missing captures or unique shutdown summary on rank {rank}")
    replays = dict.fromkeys(graphs, 0)
    families = set()
    for k, pairs in re.findall(r"(\d+)-slot batch \[([^\]]*)\]", summary[0]):
        slots = int(k)
        if slots in families:
            raise ValueError("duplicate graph family")
        families.add(slots)
        for pair in pairs.split():
            extra, count = map(int, pair.split(":"))
            key = slots, extra
            if key not in graphs or replays[key] or count <= 0:
                raise ValueError(f"invalid replay count for {key}")
            replays[key] = count
    if families != {s for s, _ in graphs}:
        raise ValueError("capture families differ from shutdown summary")
    return graphs, replays


def read(root):
    ops = [(root / f"serve_rank{i}.ops").read_bytes() for i in range(4)]
    if not ops[0] or any(b != ops[0] for b in ops[1:]):
        raise ValueError(f"empty or unequal operation streams in {root}")
    data = [parse(last_session(root / f"serve_r{i}.log"), i) for i in range(4)]
    if any(item != data[0] for item in data[1:]):
        raise ValueError(f"ranks disagree on graph sizes or replay counts in {root}")
    return data[0]


def compare(before, after):
    original, old_runs = read(before)
    changed, new_runs = read(after)
    if original.keys() != changed.keys():
        raise ValueError("different captured verification shapes")
    print("Slots  Rows  Before kernels  After kernels  Removed  Before uses  After uses")
    avoided = 0
    for key in sorted(original):
        slots, extra = key
        delta = original[key] - changed[key]
        avoided += new_runs[key] * delta
        print(f"{slots:5} {slots + extra:5} {original[key]:15} {changed[key]:14} {delta:8}"
              f" {old_runs[key]:12} {new_runs[key]:11}")
    print(f"Kernel launches avoided per GPU at the second run's batch mix: {avoided}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    compare(args.before, args.after)
