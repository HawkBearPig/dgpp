#!/usr/bin/env python3
"""Check native expert dispatch, tile admission, activity and the full TP4 reply."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from spec_interval import EXAMPLE, GATE, PARTS, TILE_MODES, identity, live
from spec_stream import load

NAMES = ("Low", "Gate", "Query", "Output", "FFN")
BLOCKS = (50, 128, 128, 96, 48)
THREADS = (32, 128, 128, 128, 96)


def resources(lines, rank, audit, clock):
    found, early, scalar, configs, graphs = {}, {}, set(), set(), set()
    for line in lines:
        if line.startswith("SPEC_SHAPE "):
            owner, graph, slots, rows = map(int, line.split()[1:5])
            if owner != rank or graph in graphs:
                raise ValueError("foreign or duplicate capture")
            graphs.add(graph)
            if slots == 1:
                scalar.add(graph)
        elif line.startswith("SPEC_EARLY_DOWN "):
            owner, graph, n = map(int, line.split()[1:])
            if owner != rank or graph in early or n not in (0, 41):
                raise ValueError("duplicate, partial or foreign native marker")
            early[graph] = n
        elif line.startswith("TILE_RESOURCE "):
            owner, g, arm, k, blocks, threads, regs, shared, local, limit = map(int, line.split()[1:])
            if (owner != rank or (g, arm, k) in found or min(blocks, threads, regs, limit) <= 0
                    or min(shared, local) < 0):
                raise ValueError("bad resource marker")
            found[g, arm, k] = (blocks, threads, regs, shared, local, limit)
        elif line.startswith("INTERVAL_TILES "):
            owner, g, mode, timed = map(int, line.split()[1:])
            if (owner != rank or timed != int(clock) or mode not in range(len(TILE_MODES))
                    or (g, mode) in configs):
                raise ValueError("foreign or inconsistent tile schedule")
            configs.add((g, mode))
        elif not clock and line.startswith("TILE_CLOCK "):
            raise ValueError("unexpected clocks")
    if (not set(range(4)) <= scalar or {g for g, n in early.items() if n} != scalar or
            early.keys() != graphs):
        raise ValueError("missing native early expert pairs")
    expected = {(g, arm, k) for g in range(4) for k in range(6)
                for arm in range(0 if audit else 1, 4)}
    if (found.keys() != expected or {g for g, _ in configs} != set(range(4))
            or len({m for _, m in configs}) != 1):
        raise ValueError("incomplete resource or schedule coverage")
    mode = TILE_MODES[next(iter(configs))[1]]
    for (g, arm, k), (blocks, threads, regs, shared, local, limit) in found.items():
        if k == 0:
            if threads != (256 if mode not in (GATE, PARTS) and arm & 1 else 512):
                raise ValueError("wrong gather shape")
        elif mode == GATE:
            if k != 2:
                if found[g, arm, k] != found[g, 1, k]:
                    raise ValueError("gate control changed another product")
            elif (clock or blocks != 128 or threads != 128 or
                  shared != (0, 49152, 32768, 49152)[arm] or limit != (3, 2, 3, 2)[arm] or
                  regs != found[g, arm | 1, k][2] or local):
                raise ValueError("gate occupancy control did not isolate capacity")
        elif mode == PARTS:
            tiled = arm >= (1, 3, 2, 2, 1)[k-1]
            if (clock or (tiled and (blocks, threads) != (BLOCKS[k-1], THREADS[k-1])) or
                    ((tiled or audit) and found[g, arm, k] != found[g, 3 if tiled else 0, k])):
                raise ValueError("wrong set of tiled projections")
        elif arm & 2 and (blocks, threads) != (BLOCKS[k-1], THREADS[k-1]):
            raise ValueError("wrong tile coverage")
    return found, mode


def clock_values(t, kind, fields):
    if not 1 <= kind <= 5 or len(fields) != BLOCKS[kind-1]*5:
        raise ValueError("incomplete block clocks")
    # Clock endpoints are local to this GPU and relative to graph entry.
    # A gather preceding the low projection and the reduction preceding
    # FFN each feed a residual kernel before the activation is available.
    m = EXAMPLE + (1, 2, 2, 2, 3)[kind-1]
    x, y = t[2*m+1] - t[0], t[2*m+2] - t[0]
    end = t[-1] - t[0]
    blocks = [tuple(fields[i:i+5]) for i in range(0, len(fields), 5)]
    if any(not 0 <= a <= b <= c <= d <= end or not 0 <= e <= d-c for a, b, c, d, e in blocks):
        raise ValueError("disordered tile events")
    if kind != 2 and any(c < y for _, _, c, _, _ in blocks):
        raise ValueError("activation used before delivery")
    # Count individual CTA leader observations. Extrema alone could incorrectly
    # imply work during an entirely idle gap between two cohorts.
    early = sum(a < y for a, *_ in blocks)
    issued = sum(b < y for _, b, *_ in blocks)
    overlap = sum(c < y and d > x for _, _, c, d, _ in blocks)
    waits = mean(c-b for _, b, c, _, _ in blocks)
    stalls = mean(v[-1] for v in blocks)
    return (early, issued, overlap, waits/1000, stalls/1000,
            (min(v[0] for v in blocks)-x)/1000, (max(v[3] for v in blocks)-x)/1000)


def clocks(logs, ranks):
    totals = defaultdict(list)
    for r, (lines, steps) in enumerate(zip(logs, ranks, strict=True)):
        seen = set()
        for line in lines:
            if not line.startswith("TILE_CLOCK "):
                continue
            owner, i, arm, kind, *values = map(int, line.split()[1:])
            if (owner != r or (i, kind) in seen or i not in steps or
                    arm not in (2, 3) or steps[i][0][1] != arm):
                raise ValueError("invalid tile clock identity")
            seen.add((i, kind))
            totals[arm, kind].append(clock_values(steps[i][1], kind, values))
        if seen != {(i, k) for i, ((_, a, _, _), _) in steps.items() if a & 2 for k in range(1, 6)}:
            raise ValueError("missing clocked CTA cohort")
    print("Mean blocks starting, issuing before delivery, post-wait span overlapping the bus.")
    print("Last four columns give us in wait, copy drain, first start and last finish vs bus start.")
    for (arm, k), data in sorted(totals.items()):
        print(arm, f"{NAMES[k-1]:7} {BLOCKS[k-1]:3}", *(f"{v:8.2f}" for v in map(mean, zip(*data))))


def analyze(root, reference, wire, clock=False):
    if not all(identity(path) for path in (root, wire)):
        raise ValueError("missing hash or swap checks")
    expected, entries, _ = load(wire, reference, wire=True)
    gates, _, ranks, _, logs = live(root, reference, expected, entries, not clock, clock_only=clock)
    values = [resources(lines, r, not clock, clock) for r, lines in enumerate(logs)]
    if not all(data == values[0] for data in values):
        raise ValueError("resources differ across ranks")
    regs, mode = values[0]
    print(len(gates), "windows, arms", *mode)
    print("4-row blocks, threads, registers, shared bytes, local bytes and resident block limit")
    for arm in range(int(clock), 4):
        for k in range(6):
            print(arm, ("Gather", *NAMES)[k], *regs[0, arm, k])
    if clock:
        clocks(logs, ranks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--wire", type=Path, required=True)
    parser.add_argument("--clock", action="store_true")
    analyze(**vars(parser.parse_args()))
