#!/usr/bin/env python3
"""Validate the five real exchanges and compare the same range in the wire replay."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from replay_report import last_session
from spec_calendar import read_misses
import spec_delivery
import spec_fold
import spec_oracle
from spec_report import check_hybrid_counts, phases, report, same_scalar_work
from spec_staged import ARMS, ORDER, check_schedule
from spec_stream import load
from spec_wire import wire_times

EXAMPLE = 100
SLIDING = (8, 13, 18, 28, 33, 38, 48, 60, 70, 75, 80, 90, 95, 100, 112, 117,
           122, 132, 137, 142, 152, 164, 174, 179, 184, 194, 199, 204)
PAYLOAD = 65216512
TARGET_US = PAYLOAD / (234 * .95) / 1000
WORDS = 27152
READER_BYTES = 34996224
NAMES = ("Original", "NoReaders", "Late", "Early")
PRIORITY = ("Original", "Fork", "Ordered", "Launch")
PIPE = ("Original", "Block", "Chain", "Split")
SUBSTITUTE = ("Original", "Read", "Ahead", "Bypass")
GROUPS = ("Original", "Small", "Large", "Both")
SPREAD = ("Original", "Spread", "First", "Chain")
ATTENTION = ("Original", "Gate", "Query", "Output")
OUTPUT = ("Original", "Direct", "Warm", "Both")
TILES = ("Native", "Compact", "Tiles", "Both")
OWN = ("Native", "Compact", "Own", "BothOwn")
GATE = ("Native", "Padded", "Slim", "SlimPad")
PARTS = ("Native", "LowFFN", "PlusQO", "All")
TILE_MODES = TILES, OWN, GATE, PARTS
FACTORIAL = GROUPS, OUTPUT, TILES, OWN, GATE
ISSUE_QUERY = ("Native", "Advance", "Defer", "NoQuery")
ISSUE_GROUPS = ("Native", "NoStart", "NoAttn", "NoInput")
ISSUE_MODES = ISSUE_QUERY, ISSUE_GROUPS, *spec_delivery.EXPERIMENTS, *spec_fold.EXPERIMENTS


def issue_mode(lines, rank):
    """Check reader assignment on every graph, interval and arm."""
    plans = [tuple(map(int, s.split()[1:])) for s in lines if s.startswith("ISSUE_PLAN ")]
    if not plans:
        return NAMES
    shapes = [tuple(map(int, s.split()[1:5])) for s in lines if s.startswith("SPEC_SHAPE ")]
    early = [tuple(map(int, s.split()[1:])) for s in lines if s.startswith("SPEC_EARLY_DOWN ")]
    if sorted(early) != sorted((rank, g, 41 if c == 1 else 0) for _, g, c, _ in shapes):
        raise ValueError("missing native expert schedule")
    widths = {g: rows for r, g, c, rows in shapes if g < 4 and c == 1 and rank == r}
    if sorted(widths.values()) != [1, 2, 3, 4]:
        raise ValueError("missing scalar reader widths")
    mode = plans[0][4]
    if mode not in range(len(ISSUE_MODES)):
        raise ValueError("unknown reader experiment")
    audit = any(s.startswith("INTERVAL_CHECK ") for s in lines)
    control = ISSUE_MODES[mode] in spec_fold.PARALLEL_STUDIES
    expected = {(rank, g, m, arm, mode, 16121856, (14 if rows == 1 else 21) << 20,
                 (7 if rows == 1 else 4) << 20)
                for g, rows in widths.items() for arm in range(0 if audit or control else 1, 4)
                for m in SLIDING}
    if len(plans) != len(expected) or set(plans) != expected:
        raise ValueError("inconsistent reader assignments")
    drain = [tuple(map(int, s.split()[1:])) for s in lines if s.startswith("ISSUE_DRAIN ")]
    fixed_drain = ISSUE_MODES[mode] in spec_fold.PROJECTION_STUDIES
    want = set()
    if fixed_drain or ISSUE_MODES[mode] == spec_fold.DRAIN:
        want = {(rank, g, m, a, int(fixed_drain or a >= 2), int(fixed_drain or a == 3))
                for g in widths for m in SLIDING for a in range(4)}
    if fixed_drain:
        spec_fold.projection_plan(lines, rank, widths, SLIDING, ISSUE_MODES[mode])
    elif any(s.startswith(("ISSUE_RELAY ", "ISSUE_BALANCE ", "ISSUE_AUX ")) for s in lines):
        raise ValueError("unexpected projection experiment")
    if len(drain) != len(want) or set(drain) != want:
        raise ValueError("different expert reader dependencies")
    if ISSUE_MODES[mode] in spec_fold.ORACLES:
        spec_oracle.plan(lines, rank, widths, SLIDING, sharing=ISSUE_MODES[mode] == spec_fold.SHARING)
    elif any(s.startswith("ISSUE_ORACLE") for s in lines):
        raise ValueError("unexpected recorded expert reads")
    if ISSUE_MODES[mode] == spec_fold.DIRECT:
        spec_oracle.direct_plan(lines, rank, widths, SLIDING)
    elif any(s.startswith("ISSUE_DIRECT") for s in lines):
        raise ValueError("unexpected live reader experiment")
    if ISSUE_MODES[mode] == spec_fold.INDEXED:
        spec_fold.indexed_plan(lines, rank, widths)
    elif any(s.startswith("ISSUE_INDEXED") for s in lines):
        raise ValueError("unexpected indexed reader experiment")
    if ISSUE_MODES[mode] in spec_fold.ROUTER_STUDIES:
        spec_fold.router_plan(lines, rank, widths, SLIDING, ISSUE_MODES[mode])
    elif any(s.startswith(("ISSUE_ROUTER ", "ISSUE_ROUTER_GRID ")) for s in lines):
        raise ValueError("unexpected router experiment")
    return ISSUE_MODES[mode]


def identity(root):
    """Validate rank snapshots when the launcher recorded them."""
    paths = [root / f"ranks-{when}.log" for when in ("boot", "final")]
    if not any(path.exists() for path in paths):
        return None
    if not all(path.exists() for path in paths):
        raise ValueError("incomplete process snapshots")
    snapshots = []
    for path in paths:
        rows = [line.split() for line in path.read_text().splitlines() if "VmSwap:" in line]
        if (len(rows) != 4 or any(len(row) < 6 or row[2:5] != ["VmSwap:", "0", "kB"]
                                  for row in rows) or len({row[0] for row in rows}) != 4):
            raise ValueError("missing or swapped rank")
        snapshots.append({row[0]: (row[1], row[5]) for row in rows})
    hashes = {digest for _, digest in snapshots[0].values()}
    if snapshots[0] != snapshots[1] or len(hashes) != 1 or len(next(iter(hashes))) != 64:
        raise ValueError("process or binary mismatch")
    return hashes.pop()


def schedule(logs):
    result = set()
    for rank, lines in enumerate(logs):
        mode = issue_mode(lines, rank)
        tiles = [tuple(map(int, s.split()[1:])) for s in lines if s.startswith("INTERVAL_TILES ")]
        if tiles:
            if (mode != NAMES or any(len(t) != 4 or t[2] not in range(len(TILE_MODES)) or t[3] for t in tiles)
                    or sorted(tiles) != [(rank, g, tiles[0][2], 0) for g in range(4)]):
                raise ValueError("inconsistent or clocked tile schedule")
            mode = TILE_MODES[tiles[0][2]]
        for tag, names in (("INTERVAL_ORDER ", PRIORITY), ("INTERVAL_PIPE ", PIPE),
                           ("INTERVAL_REPLAY ", SUBSTITUTE), ("INTERVAL_GROUPS ", GROUPS),
                           ("INTERVAL_SPREAD ", SPREAD), ("INTERVAL_ATTENTION ", ATTENTION),
                           ("INTERVAL_OUTPUT ", OUTPUT)):
            tags = [tuple(map(int, s.split()[1:])) for s in lines if s.startswith(tag)]
            if tags:
                if mode != NAMES or sorted(tags) != [(rank, g) for g in range(4)]:
                    raise ValueError("inconsistent graph control")
                mode = names
        result.add(mode)
    if len(result) != 1:
        raise ValueError("different schedules across ranks")
    return result.pop()


def markers(lines, rank, graphs):
    plans, observed = {}, set()
    required = WORDS + spec_fold.extra_words(issue_mode(lines, rank))
    for line in lines:
        if not line.startswith("SPEC_INTERVAL "):
            continue
        r, g, rows, check, count, readers, size, words, *layout = map(int, line.split()[1:])
        gates = tuple(layout[::2])
        if (r != rank or g not in graphs or g in plans or graphs[g][:2] != (1, rows) or
                check not in (0, 1) or gates not in ((EXAMPLE,), SLIDING) or len(gates) != count
                or layout[1::2] != [PAYLOAD]*count or readers != count*(8 if rows >= 3 else 10)
                or size != count*READER_BYTES or words != required):
            raise ValueError("invalid or duplicate interval plan")
        for m in gates:
            if graphs[g][2][m:m+5] != [v*rows for v in (1536, -3072, -1600, 3072, -3072)]:
                raise ValueError("different wire sizes")
        observed.add((check, gates))
        plans[g] = readers, size
    if set(plans) != set(range(4)) or len(observed) != 1:
        raise ValueError("incomplete or inconsistent interval plans")
    check, gates = observed.pop()
    return check, gates, plans


def audit_checks(lines, rank, steps, n, expected):
    checked, routed = set(), set()
    for line in lines:
        if not line.startswith(("INTERVAL_CHECK ", "INTERVAL_ROUTE ")):
            continue
        tag, *fields = line.split()
        owner, i, *values = map(int, fields)
        if owner != rank or i not in steps:
            raise ValueError("unrecognized interval check")
        if tag == "INTERVAL_CHECK":
            if i in checked or values != [steps[i][0][1], 0]:
                raise ValueError(f"duplicate check or numerical mismatch at rank {rank} step {i}")
            checked.add(i)
        else:
            want = [x for ids in expected[i % n] for x in (len(ids), *ids)]
            if i in routed or values != want:
                raise ValueError("expert lists differ from wire replay")
            routed.add(i)
    if checked != set(range(3*n, len(steps))) or routed != set(range(2*n, len(steps))):
        raise ValueError("incomplete numerical check")


def live(root, reference, expected, entries, check, clock_only=False, *, timeline=False):
    graphs, ranks = report(root, reference, ["series.json"], True, check_only=True)
    replies = phases(root/"series.json")
    n = len(entries)
    if len(replies) != (6 if check or clock_only else 18) or len(ranks[0]) != n*len(replies):
        raise ValueError("wrong number of replies or steps")
    logs = [last_session(root/f"serve_r{rank}.log").splitlines() for rank in range(4)]
    cross = {spec_delivery.direction(lines, r) for r, lines in enumerate(logs)}
    if len(cross) != 1 or (cross != {0} and (check or clock_only or
            schedule(logs) not in (spec_delivery.RESIDUAL, *spec_fold.EXPERIMENTS))):
        raise ValueError("inconsistent or unexpected step rotation")
    sign = cross.pop()
    if not check and not clock_only and not sign:
        check_schedule(graphs, ranks[0], replies)
    for b, reply in enumerate(replies):
        path = []
        if reply["engine"]["decode_steps"] != n:
            raise ValueError("changed step count")
        for i in range(b*n, (b+1)*n):
            (g, a, start, end), _ = ranks[0][i]
            if a != spec_delivery.step_arm(b, i % n, sign):
                raise ValueError("changed intervention order")
            path.append((graphs[g], start, end))
        if b >= 1 and not same_scalar_work(expected, (reply, path)):
            raise ValueError("wire and live workload differ")
    plans = []
    for rank, steps in enumerate(ranks):
        lines = logs[rank]
        check_hybrid_counts(lines, rank, graphs)
        plans.append(markers(lines, rank, graphs))
        mode = issue_mode(lines, rank)
        if mode in spec_fold.EXPERIMENTS:
            spec_fold.resources(lines, rank, graphs, clock_only and not timeline)
        if mode in spec_fold.ORACLES:
            spec_oracle.verify(lines, rank, steps, entries, SLIDING, check, sharing=mode == spec_fold.SHARING)
        if mode == spec_fold.DIRECT:
            widths = {g: graphs[g][1] for g in range(4)}
            layers = spec_oracle.direct_plan(lines, rank, widths, SLIDING)
            spec_oracle.direct_checks(lines, rank, steps, entries, SLIDING, layers, check)
        if mode == spec_fold.INDEXED:
            from spec_regions import regions
            from spec_report import intervals
            for g in range(4):
                shape = graphs[g]
                sites = tuple(a//2 for group, a, _ in regions(intervals(*shape)) if group == "Five indexed")
                if sites != spec_fold.INDEXED_SITES or any(
                        shape[2][m:m+5] != [v*shape[1] for v in (1536, -3072, -1728, 3072, -3072)]
                        for m in sites):
                    raise ValueError("different indexed exchanges")
        if mode in spec_delivery.EXPERIMENTS:
            spec_delivery.validate(lines, rank, steps, {g: v[1] for g, v in graphs.items()},
                                   SLIDING, mode == spec_delivery.RESIDUAL)
        elif any(s.startswith("ISSUE_MATCH ") for s in lines):
            raise ValueError("unexpected delivery control")
        if check:
            audit_checks(lines, rank, steps, n, [e[3] for e in entries])
        elif any(s.startswith(("INTERVAL_CHECK ", "INTERVAL_ROUTE ")) for s in lines):
            raise ValueError("unexpected numerical observers during timing")
    if any(p != plans[0] or p[0] != check for p in plans):
        raise ValueError("different intervention or check status")
    _, gates, plan = plans[0]
    for _, fixed, positions, _ in entries:
        for m in gates:
            if (m not in positions.values() or m+5 not in positions.values() or sum(fixed[m+1:m+5]) != PAYLOAD
                    or fixed[m] or fixed[m+5]):
                raise ValueError("replay addresses do not match live interval")
    if check:
        rows = sum(t[0][1] for t in expected[1])
        mode = schedule(logs)
        words = len(gates)*(WORDS + spec_fold.extra_words(mode))
        if mode == spec_fold.INDEXED:
            words += spec_fold.INDEXED_WORDS
        print(root.name, f"{4*3*rows*words:,} 16-bit words compared, zero differences.",
              "All 41 layer routes match every wire step.")
    return gates, plan, ranks, replies, logs


def interval_ns(t, m):
    # Real collecting kernel entry through the last completing block.
    # Include any work displaced into either adjacent expert in 'outer'.
    start, end = 2*m+1, 2*(m+5)
    return (t[end]-t[start], t[end+1]-t[start-1],
            *(t[k+1]-t[k] for k in range(start, end)))


def wire_ranges(lines, rank, n, gates, positions):
    layouts, runs = wire_times(lines, rank, n)
    if {v[3] for v in layouts.values()} != {512}:
        raise ValueError("wire replay must use live gather size")
    due = {}
    for line in lines:
        if line.startswith("WIRE_DUE "):
            _, _, graph, arm, _, _, *codes = line.split()
            due[int(graph), int(arm)] = [int(c)//2 for c in codes]
    if not due:
        raise ValueError("need transfer deadlines")
    result = defaultdict(list)
    for line in lines:
        if not line.startswith("WIRE_TRIAL "):
            continue
        _, i, graph, arm, _, _, *ticks = map(int, line.split()[1:])
        if arm not in (1, 2, 3):
            continue
        cuts = runs[i-n][arm][6]
        for m in gates:
            # The Gated reader spans all four fixed bins, OneAhead
            # and Bound18 have one or more groups per nonempty bin.
            j = positions.index(m)
            lo, hi = cuts[j][1], cuts[j+1][0]
            first = 2*(j+1) if arm == 1 else due[graph,arm].index(m+1)
            last = first if arm == 1 else len(due[graph,arm])-1-due[graph,arm][::-1].index(m+4)
            begin = min(ticks[2*m], ticks[478+2*first])
            end = max(ticks[2*m+9], ticks[478+2*last+1])
            if not lo <= begin < end <= hi:
                raise ValueError("replay crosses routed boundary")
            result[arm, m].append((end-begin, hi-lo))
    return result


def show_wire(root, entries, gates):
    values = defaultdict(list)
    n = len(entries)
    positions = tuple(entries[0][2][j] for j in range(41))
    for rank in range(4):
        lines = last_session(root/f"serve_r{rank}.log").splitlines()
        for key, samples in wire_ranges(lines, rank, n, gates, positions).items():
            values[key].extend(samples)
    for arm, label in enumerate(("Gated", "OneAhead", "Bound18"), 1):
        for group in [(EXAMPLE,), gates] if len(gates) > 1 else [gates]:
            data = [t for m in group for t in values[arm, m]]
            if len(data) != n*16*len(group):
                raise ValueError("incomplete paired wire intervals")
            duration, bracket = map(mean, zip(*data))
            print(f"{label:12} {len(group):2} windows   {duration/1000:8.3f} us",
                  f" {PAYLOAD/duration:6.2f} GB/s   expert brackets {bracket/1000:8.3f} us")


def by_reply(ranks, b, n, gates):
    series = []
    steps = []
    for r in ranks:
        for i in range(b*n, (b+1)*n):
            t = r[i][1]
            steps.append(t[-1]-t[0])
            series.extend(interval_ns(t, m) for m in gates)
    return tuple(map(mean, zip(*series))), mean(steps)


def paired(values, a, b):
    deltas = []
    for j, order in enumerate(ORDER):
        offset = 2+j*4
        deltas.append(values[offset+order.index(b)] - values[offset+order.index(a)])
    return deltas


def interactions(values):
    """Change in the first intervention's effect when the second is also active."""
    return [both-large for both, large in zip(paired(values, 2, 3), paired(values, 0, 1))]


def tile_budget(work, names):
    """Report the spread across replies. Blocks and ranks are correlated."""
    print(f"95% of 234 GB/s of matrix payload requires {TARGET_US:.3f} us.")
    for a, label in enumerate(names):
        windows = [v[0] for b, v in work.items() if ARMS[b] == a]
        core = [v[0]/1000 for v in windows]
        print(f"{label:9} min/max us {min(core):.2f} {max(core):.2f}",
              f"within target {sum(x <= TARGET_US for x in core)}/{len(core)}",
              f"mean low gather through attention {mean(v[6]+v[7] for v in windows)/1000:.2f} us")


def band_edges(reader, indexed=False):
    # The second set zooms in on sum delivery through the next latent
    # entry. It overlaps the closing band and must never be added to it.
    if reader:
        return (8, 9, 10, 11), ("before_gather", "in_gather", "after_gather")
    if indexed:
        return (0, 1, 10, 11), ("prior_expert", "indexed_transition", "following_expert")
    return (1, 5, 7, 10), ("opening", "attention", "closing")


def profile(gates, counters, convert, steps, start, n, *, full=False, reader=False, indexed=False):
    # Use exactly the same interior as the whole-step PM integrator. The
    # sub-ranges abut at the low gather and attention reduction entries.
    # Shift all endpoints together to check sensitivity to clock alignment.
    windows = []
    edges, _ = band_edges(reader, indexed)
    indices = range(start, start+n) if full else range(start+1, start+n-2)
    for i in indices:
        ts = steps[i][1]
        for m in gates:
            times = [convert(ts[2*m+j]) for j in edges]
            durations = tuple(t-s for s, t in zip(times, times[1:]))
            values = []
            for shift in (0, -5000, 5000):
                counts = [counters.at(t+shift) for t in times]
                values.extend(t-s for s, t in zip(counts, counts[1:]))
            windows.append((*durations, *values))
    return tuple(map(mean, zip(*windows)))


def fold_bands(names, detail, free_ranks, gates, n, *, reader=False):
    """Contrast pulse-aligned volumes with uninstrumented time at the same positions."""
    print(f"Per site, free us, sampled us, L2 read-miss MB, delta MB vs {names[0].lower()} at 0/-5/+5 us")
    if set(detail) != set(range(2, len(ARMS))) or any(len(v) != 4 for v in detail.values()):
        raise ValueError("incomplete band sweeps")
    samples = {b: tuple(map(mean, zip(*values, strict=True))) for b, values in detail.items()}
    edges, labels = band_edges(reader, names == spec_fold.INDEXED)
    for j, label in enumerate(labels):
        left, right = edges[j:j+2]
        free = {b: mean((ts[2*m+right]-ts[2*m+left])/1000
                        for steps in free_ranks for i in range(b*n, (b+1)*n)
                        for ts in [steps[i][1]] for m in gates) for b in samples}
        mb = [{b: x[shift+j]/1e6 for b, x in samples.items()} for shift in (3, 6, 9)]
        for a, name in enumerate(names):
            group = [b for b in samples if ARMS[b] == a]
            print(name, label, f"{mean(free[b] for b in group):.3f}",
                  f"{mean(samples[b][j] for b in group)/1000:.3f}",
                  f"{mean(mb[0][b] for b in group):.3f}",
                  *(f"{mean(paired(row, 0, a)):+.3f}" for row in mb))


def show_timing(root, ranks, replies, n, gates, names):
    if names in (SUBSTITUTE, GROUPS, ATTENTION):
        print("Recorded product outputs. Times include restoration and are invalid for serving rates.")
    if names in spec_delivery.EXPERIMENTS:
        print("Recorded deliveries. Exchange spans overlap computation. Engine includes comparison.")
    print(root.name, "mean us per interval, GB/s of matrix payload and mean ms per decode step")
    print("Schedule   N     Core    Outer   GB/s    Sum    Out  Gather   Low  Gather    Attn",
          "    Sum  Input  Gather   Graph  Engine")
    for group in [(EXAMPLE,), gates] if len(gates) > 1 else [gates]:
        work = {b: by_reply(ranks, b, n, group) for b in range(2, 18)}
        engine = {b: p["engine"]["step_ms"]/n for b, p in enumerate(replies)}
        core = {b: v[0][0]/1000 for b, v in work.items()}
        outer = {b: v[0][1]/1000 for b, v in work.items()}
        for a, name in enumerate(names):
            keys = [b for b in work if ARMS[b] == a]
            avg = mean(core[b] for b in keys)
            graph = mean(work[b][1] for b in keys)/1e6
            parts = [mean(v)/1000 for v in zip(*(work[b][0][2:] for b in keys))]
            rate = "     -" if name == "Bypass" or names in spec_delivery.EXPERIMENTS else f"{PAYLOAD/avg/1000:6.2f}"
            print(f"{name:9} {len(group):2d} {avg:8.3f} {mean(outer[b] for b in keys):8.3f}",
                  rate, *(f"{v:6.2f}" for v in parts),
                  f"{graph:7.3f} {mean(engine[b] for b in keys):7.3f}")
        if names in TILE_MODES:
            tile_budget(work, names)
        comparisons = ((0, 1), (0, 2), (2, 3), (1, 3), (0, 3)) if names in FACTORIAL else (
            (0, 1), (1, 2), (2, 3), (0, 3))
        if names in (ATTENTION, SPREAD, *ISSUE_MODES):
            comparisons = ((0, 1), (0, 2), (0, 3))
        if names in spec_delivery.EXPERIMENTS:
            comparisons = ((0, 1), (1, 2), (1, 3))
        if names == PARTS:
            comparisons = ((0, 1), (1, 2), (2, 3), (0, 2), (0, 3))
        for a, b in comparisons:
            diff = paired(core, a, b)
            print(f"{names[b]} minus {names[a]}   Core us {mean(diff):+.2f}",
                  "by sweep", *(f"{d:+.2f}" for d in diff),
                  f" Outer us {mean(paired(outer, a, b)):+.2f}",
                  f" Engine ms {mean(paired(engine, a, b)):+.3f}")
        if names in FACTORIAL:
            print(f"Interaction us {mean(interactions(core)):+.2f} by sweep",
                  *(f"{v:+.2f}" for v in interactions(core)),
                  f" Engine ms {mean(interactions(engine)):+.3f}")
    print(f"Engine {names[3]} minus {names[0]} ms/step by sweep",
          *(f"{d:+.3f}" for d in paired(engine, 0, 3)))


def analyze(root, reference, wire, audit, counters=None, unsampled=None, distributed=False,
            arrival_us=None):
    if arrival_us is not None:
        if not 0 < arrival_us < float("inf"):
            raise ValueError("expected a positive finite lead in microseconds")
        distributed = True
    threshold_ns = 25000 if arrival_us is None else arrival_us * 1000
    digest = identity(root)
    if identity(audit) != digest:
        raise ValueError("different numerical and timing executables")
    wire_digest = identity(wire)
    expected, entries, _ = load(wire, reference, wire=True)
    checked, coverage, _, _, observed = live(audit, reference, expected, entries, True)
    gates, plan, ranks, replies, logs = live(root, reference, expected, entries, False)
    names = schedule(logs)
    if names != schedule(observed) or not set(gates) <= set(checked) or any(
            x*len(gates) != y*len(checked) for g in plan for x, y in zip(coverage[g], plan[g])):
        raise ValueError("timed plan outside checked coverage")
    if names in ISSUE_MODES and (not digest or not wire_digest or gates != SLIDING):
        raise ValueError("reader study requires full coverage and rank snapshots")
    sign = spec_delivery.direction(logs[0], 0)
    if distributed:
        if names not in spec_fold.EXPERIMENTS:
            raise ValueError("distributed report requires a live fold comparison")
        from spec_distributed import Regions, arrivals
    if unsampled and (not counters or names not in spec_fold.EXPERIMENTS):
        raise ValueError("unsampled companion requires a live residual study with counters")
    if names in spec_fold.EXPERIMENTS:
        spec_fold.match(observed, logs, names)
        indexed = names == spec_fold.INDEXED
        measured = spec_fold.INDEXED_SITES if indexed else gates
        if counters:
            if sign or not unsampled or identity(unsampled) != digest:
                raise ValueError("need two whole-reply runs of the same executable")
            _, _, free_ranks, free, free_logs = live(unsampled, reference, expected, entries, False)
            if (schedule(free_logs) != names or spec_delivery.direction(free_logs[0], 0) or
                    any(s.startswith(("CALIBRATE ", "PULSES ", "KT ")) for lines in free_logs for s in lines)):
                raise ValueError("companion changed the schedule or enabled instrumentation")
            spec_fold.match(observed, free_logs, names)
            detail, reader = defaultdict(list), defaultdict(list)
            if distributed:
                regions = Regions(expected, entries, free_ranks, ranks, sliding_sites=gates)

            def collect_fold(b, *args):
                detail[b].append(profile(measured, *args, full=True, indexed=indexed))
                if names in (spec_fold.SHARING, spec_fold.DIRECT):
                    reader[b].append(profile(gates, *args, full=True, reader=True))
                if distributed:
                    regions.collect(b, *args)

            misses = read_misses(logs, counters, ranks, len(entries), 4, observe=collect_fold)
            spec_fold.traffic(names, free, misses, paired)
            fold_bands(names, detail, free_ranks, measured, len(entries))
            if reader:
                fold_bands(names, reader, free_ranks, gates, len(entries), reader=True)
            if distributed:
                regions.report(names, misses)
                arrivals(names, expected, free_ranks, len(entries), threshold_ns)
            return
        if distributed:
            arrivals(names, expected, ranks, len(entries), threshold_ns)
        if not sign and not indexed:
            show_timing(root, ranks, replies, len(entries), gates, names)
        elif not sign:
            print(root.name, "whole replies, decode tokens/s, cold prefill s, engine ms/step")
            from spec_report import summary
            for arm, label in enumerate(names):
                free = [p for b, p in enumerate(replies) if b >= 2 and ARMS[b] == arm]
                print(label, *(f"{x:.5f}" for x in summary(free)[:3]))
        else:
            print(root.name, "within-reply step rotation", sign)
        if names == spec_fold.DIRECT:
            widths = {}
            for r, lines in enumerate(logs):
                for line in lines:
                    if line.startswith("SPEC_SHAPE "):
                        rank, g, slots, rows = map(int, line.split()[1:5])
                        if rank == r and g < 4 and slots == 1 and widths.setdefault(g, rows) != rows:
                            raise ValueError("inconsistent live reader widths")
            print("ReaderRun", root.name, digest, sign, *(widths[g] for g in range(4)))
        spec_fold.effects(ranks, len(entries), measured, paired, names, sign)
        return
    if sign:
        if counters:
            raise ValueError("per-reply traffic cannot separate mixed steps")
        print(root.name, "within-reply step rotation", sign, "paired by position and sweep")
        matched = spec_delivery.regroup(ranks, len(entries), sign)
        spec_delivery.residual_effects(matched, len(entries), gates, paired)
        return
    if names in TILE_MODES:
        from spec_tiles import resources

        if not digest or not wire_digest:
            raise ValueError("missing tile experiment rank snapshots")
        shapes = []
        for r, (audit_lines, live_lines) in enumerate(zip(observed, logs, strict=True)):
            audited, _ = resources(audit_lines, r, True, False)
            timed, _ = resources(live_lines, r, False, False)
            if any(timed[key] != audited[key] for key in timed):
                raise ValueError("different kernels in numerical and timing graphs")
            shapes.append(audited)
        if any(v != shapes[0] for v in shapes):
            raise ValueError("resource measurements differ across ranks")
    show_wire(wire, entries, gates)
    show_timing(root, ranks, replies, len(entries), gates, names)
    if names in spec_delivery.EXPERIMENTS:
        spec_delivery.baseline_spread(ranks, len(entries))
    if names in spec_delivery.MODES:
        spec_delivery.show(logs, ranks, len(entries), gates, names, paired)
    if names == spec_delivery.RESIDUAL:
        spec_delivery.residual_effects(ranks, len(entries), gates, paired)
    if counters:
        detail = defaultdict(list)

        def collect(b, *args):
            detail[ARMS[b]].append(profile(gates, *args))

        misses = read_misses(logs, counters, ranks, len(entries), 4, observe=collect)
        for a, name in enumerate(names):
            values = [v for b, v in misses.items() if ARMS[b] == a]
            print(name, "L2 read-miss MB/step, full/interior and +/-5 us",
                  *(f"{mean(field)/1e6:.2f}" for field in zip(*values)))
            if a and names in ISSUE_MODES:
                for k, label in enumerate(("full", "interior")):
                    d = paired({b: v[k]/1e6 for b, v in misses.items()}, 0, a)
                    print(label, "minus Native MB/step", f"{mean(d):+.2f}", "by sweep",
                          *(f"{v:+.2f}" for v in d))
            fields = list(map(mean, zip(*detail[a])))
            print(name, "interval L2 read-miss MB, total and -5/+5 us",
                  *(f"{sum(fields[i:i+3])/1e6:.3f}" for i in (3, 6, 9)),
                  f"rate {sum(fields[3:6])/sum(fields[:3]):.2f} GB/s")
            print("  Prior to LowGather / until AttnSum / through InGather, MB and us",
                  *(f"{fields[k+3]/1e6:.2f}/{fields[k]/1e3:.2f}" for k in range(3)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--wire", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--counters", type=Path, nargs=4)
    parser.add_argument("--unsampled", type=Path)
    parser.add_argument("--distributed", action="store_true",
                        help="check rank arrival bounds and partition complete steps with counters")
    parser.add_argument("--arrival-us", type=float,
                        help="enable the distributed report with a different lead threshold (default 25 us)")
    analyze(**vars(parser.parse_args()))
