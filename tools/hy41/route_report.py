#!/usr/bin/env python3
"""Compare live TP4 route-driven lookahead at matched C1–4 code positions."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median
from typing import NamedTuple

from replay_report import last_session, signature

STEPS = 99
WIDTH_STEPS = {1: STEPS, 2: 47, 3: 47, 4: 47}
LAYERS = 41
TOP_K = 16
EXPERTS = 512
MODES = ("Original", "Empty", "Touch", "Lines1", "Lines2", "Lines4", "Load1", "Load2")
REPEATS = 2 * len(MODES)


def positions(rows=1):
    """Exclude both endpoints and keep complete predecessor cycles."""
    return range(1, 1 + (WIDTH_STEPS[rows] - 2) // len(MODES) * len(MODES))


class Sample(NamedTuple):
    ms: float
    state: int
    routes: int
    bus: int
    products: int
    duration: int
    lead: int
    margin: int
    overlap: int
    ahead: int
    finished: int


def mode(index, rows=1):
    rep, pos = divmod(index, WIDTH_STEPS[rows])
    return (min(rep, REPEATS - 1 - rep) + pos * (pos + 1) // 2) % len(MODES)


def indices(pos, arm, rows=1):
    """The same token under one arm in each of the two reversed sweeps."""
    rep = (arm - pos * (pos + 1) // 2) % len(MODES)
    steps = WIDTH_STEPS[rows]
    return steps * rep + pos, steps * (REPEATS - 1 - rep) + pos


def samples(lines, rank, rows=1):
    result, layouts = [], 0
    marker = "HY41_ROUTE " if rows == 1 else f"HY41_ROUTE{rows} "
    for line in lines:
        if not line.startswith(marker):
            continue
        _, kind, owner, *fields = line.split()
        if int(owner) != rank:
            raise ValueError(f"unexpected rank in {line}")
        if kind == "layout":
            if tuple(map(int, fields)) != (LAYERS, 217, 1769472):
                raise ValueError(f"unexpected TP4 layout in {line}")
            layouts += 1
            continue
        if kind != "sample" or len(fields) != 13:
            raise ValueError(f"unrecognized diagnostic line {line}")
        index, arm = map(int, fields[:2])
        record = Sample(float(fields[2]), *map(int, fields[3:]))
        if (index != len(result) or arm != mode(index, rows) or not math.isfinite(record.ms)
                or record.ms <= 0 or not 0 < record.state < 2**64
                or min(record.bus, record.products) <= 0
                or record.bus + record.products > record.ms * 1e6):
            raise ValueError(f"missing or invalid observation in {line}")
        if arm == 0:
            if record.routes or any(record[5:]):
                raise ValueError(f"original graph has reader data in {line}")
        elif (not 0 < record.routes < 2**64 or record.duration <= 0
              or not 0 <= record.finished <= record.ahead <= LAYERS
              or not 0 <= record.overlap <= min(record.duration, record.bus)
              or record.lead - record.margin != record.duration - record.bus):
            raise ValueError(f"invalid reader interval in {line}")
        result.append(record)
    if layouts != 2 or len(result) != WIDTH_STEPS[rows] * REPEATS:
        raise ValueError(f"incomplete diagnostic on rank {rank}")
    return result


def route_tables(lines, rank, rows=1):
    """Keep assignment order, including every row that shares a tile."""
    result = {}
    steps = WIDTH_STEPS[rows]
    for line in lines:
        if not line.startswith("HY41_ROUTE_TABLE "):
            continue
        owner, width, pos, layer, *ids = map(int, line.split()[1:])
        if owner != rank or width not in WIDTH_STEPS:
            raise ValueError(f"unexpected route table owner or width in {line}")
        if width != rows:
            continue
        key = pos, layer
        if (not 0 <= pos < steps or not 0 <= layer < LAYERS or key in result
                or len(ids) != rows * TOP_K or not 0 <= min(ids) <= max(ids) < EXPERTS
                or any(len(set(ids[i:i + TOP_K])) != TOP_K for i in range(0, len(ids), TOP_K))):
            raise ValueError(f"invalid or duplicate assignments in {line}")
        result[key] = tuple(ids)
    # The original C1 log format included signatures only.
    if (rows != 1 or result) and len(result) != steps * LAYERS:
        raise ValueError(f"missing route tables on rank {rank}")
    return result


def route_tag(tables, pos):
    """Same order and 64-bit wrapping as the device diagnostic's host check."""
    tag = 14695981039346656037
    for layer in range(LAYERS):
        for value in tables[pos, layer]:
            tag = ((tag ^ value) * 1099511628211) % 2**64
    return tag


def check_positions(ranks, rows=1, tables=None):
    steps = WIDTH_STEPS[rows]
    if len(ranks) != 4:
        raise ValueError("need all four TP4 ranks")
    if tables is not None:
        if len(tables) != 4 or any(t != tables[0] for t in tables[1:]):
            raise ValueError("ordered assignments differ across ranks")
    if rows > 1 and (not tables or not tables[0]):
        raise ValueError("missing multi-row route tables")
    for pos in range(steps):
        group = [v for data in ranks for v in data[pos::steps]]
        if len({s.state for s in group}) != 1 or len({s.routes for s in group if s.routes}) != 1:
            raise ValueError(f"hidden state or expert selection differs at position {pos}")
        if tables and tables[0]:
            expected = route_tag(tables[0], pos)
            if any(s.routes and s.routes != expected for s in group):
                raise ValueError(f"assigned experts differ from trace at position {pos}")


def changes(ranks, arm, control, rows=1):
    """Pair before pooling. Show the sweeps and slow rank skew separately."""
    deltas, spreads = [], []
    for pos in positions(rows):
        pair = []
        for i, j in zip(indices(pos, arm, rows), indices(pos, control, rows)):
            pair.append([r[i].ms - r[j].ms for r in ranks])
            values = [r[i].ms for r in ranks]
            spreads.append(max(values) - min(values))
        deltas.append(pair)
    by_position = [mean(mean(sweep) for sweep in pair) for pair in deltas]
    sweeps = [mean(mean(pair[d]) for pair in deltas) for d in range(2)]
    by_rank = [median(mean(s[k] for s in pair) for pair in deltas) for k in range(4)]
    return by_position, sweeps, by_rank, max(spreads)


def collect(root, host, port, rows=None):
    """Stagger each code burst inside the world's 120 ms admission window."""
    from layer_report import collect as stagger

    widths = WIDTH_STEPS if rows is None else {rows: WIDTH_STEPS[rows]}
    stagger(root, host, port, widths=widths, repeats=REPEATS)


def verify_inputs(root, reference, rows=1):
    streams = [(root / f"serve_rank{r}.ops").read_bytes() for r in range(4)]
    if not streams[0] or len(set(streams)) != 1:
        raise ValueError("missing or unequal operation streams")
    if reference.is_dir():
        reference = reference / f"free{rows}.json"
    control, = json.loads(reference.read_text())["phases"]
    expected = signature(control)
    steps = WIDTH_STEPS[rows]
    phases = json.loads((root / f"repeated{rows}.json").read_text())["phases"]
    def order(phase):
        return [r["prompt_sha256"] for r in phase["requests"]]

    if (expected[:3] != (steps, steps * rows, steps * rows) or len(control["requests"]) != rows
            or any(r["usage"]["completion_tokens"] != steps + 1 for r in control["requests"])
            or len(phases) != REPEATS
            or any(signature(p) != expected or order(p) != order(control) for p in phases)):
        raise ValueError(f"expected sixteen ordered cold C{rows} bursts of {steps} decode steps")


def report(root, reference, rows=1):
    verify_inputs(root, reference, rows)
    steps = WIDTH_STEPS[rows]
    logs = [last_session(root / f"serve_r{r}.log").splitlines() for r in range(4)]
    ranks = [samples(lines, rank, rows) for rank, lines in enumerate(logs)]
    tables = [route_tables(lines, rank, rows) for rank, lines in enumerate(logs)]
    check_positions(ranks, rows, tables)
    paired = positions(rows)
    print(f"Verified {REPEATS * rows} cold replies at C{rows} and {steps} final-state"
          " and route positions per rank.")
    if tables[0]:
        tiles = [len(set(tables[0][p, j])) for p in paired for j in range(LAYERS)]
        print(f"Each layer used {mean(tiles):.2f} distinct tiles on average"
              f" ({min(tiles)} to {max(tiles)}) for {rows * TOP_K} assignments.")
    print(f"Complete graph ms on {len(paired)} paired positions. Negative changes are faster.")
    print("Arm        Graph   vsOrig    Mean   Median  Wins    Sweep 1/2      Rank medians   MaxSpread")
    print("Mean, median, wins, sweep changes and rank medians use Empty as control.")
    groups = []
    for arm, name in enumerate(MODES):
        group = [r[i] for p in paired for i in indices(p, arm, rows) for r in ranks]
        groups.append(group)
        orig = changes(ranks, arm, 0, rows)[0]
        diff, sweeps, medians, spread = changes(ranks, arm, 1, rows)
        print(f"{name:<8} {mean(s.ms for s in group):7.3f} {mean(orig):+8.3f}"
              f" {mean(diff):+7.3f} {median(diff):+8.3f} {sum(d < 0 for d in diff):5d}"
              f" {sweeps[0]:+7.3f}/{sweeps[1]:+7.3f}"
              f" {min(medians):+7.3f}..{max(medians):+7.3f} {spread:9.3f}")
    print("Per layer means in us. Lead precedes gather start, margin precedes gather completion.")
    print("Gap runs from gather completion to latent reduction. Overlap measures reader activity,")
    print("including hint issue, without measuring cache fill. Percentages use gather completion.")
    print("Arm       Gather     Gap  Reader    Lead  Margin Overlap  Started% Finished%")
    for name, group in zip(MODES, groups):
        us = [mean(v) / (1000 * LAYERS) for v in list(zip(*group))[3:9]]
        counts = [100 * mean(v) / LAYERS for v in list(zip(*group))[9:]]
        print(f"{name:<8}" + "".join(f" {t:7.2f}" for t in us)
              + ("".join(f" {c:9.2f}" for c in counts) if name != "Original" else "         —         —"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="log directory of the diagnostic world")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--collect", action="store_true",
                        help="run 16 ordered cold bursts per width on a fresh plain TP4 route replay"
                             " with admission_gather_ms=120")
    action.add_argument("--reference", type=Path, help="cold reference file or directory")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18741)
    parser.add_argument("--rows", type=int, choices=WIDTH_STEPS,
                        help="C1 with 100 tokens or C2–4 with 48 tokens. Collect all widths"
                             " in order or summarize C1 by default")
    args = parser.parse_args()
    if args.collect:
        collect(args.root, args.host, args.port, args.rows)
    else:
        report(args.root, args.reference, args.rows or 1)
