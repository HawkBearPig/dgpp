#!/usr/bin/env python3
"""Causal controls for a live, depth-three TP4 speculative reply."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from replay_report import last_session
from spec_calendar import read_misses
from spec_stream import load
from spec_interval import identity, audit_checks
from spec_report import MESSAGES, check_hybrid_counts, intervals, phases, report, same_scalar_work
from spec_staged import ARMS, check_schedule, complete_ms

TAIL = (216, 218, 221, 224, 227, 230, 233, 235, 237)
RANKS = range(4)
US = 1000
MS = 1000 * US


def doses(j, step, arm):
    duration = 24000 if (j + step//4) % 2 else 6000
    return tuple(duration if arm == 3 or arm == 2 and (step+j) % 4 == r else 0 for r in RANKS)


def markers(lines, rank, graphs):
    fields = [tuple(map(int, s.split()[1:])) for s in lines if s.startswith("SPEC_CRITICAL ")]
    if (any(len(t) != 5 or t[3] not in range(7) or t[4] not in (0, 1) for t in fields)
            or sorted(t[:3] for t in fields) != [(rank, g, graphs[g][1]) for g in range(4)]
            or len({t[3:] for t in fields}) != 1):
        raise ValueError("missing or inconsistent dependency graph markers")
    mode, audit = fields[0][3:]
    captures = [tuple(map(int, s.split()[1:])) for s in lines if s.startswith("SPEC_EARLY_DOWN ")]
    # Older serial diagnostics predate these markers. A native comparison
    # always needs positive evidence that the graph being cloned uses it.
    if mode == 6 or captures:
        expected = [(rank, g, 41 if mode == 6 and graphs[g][0] == 1 else 0)
                    for g in range(len(graphs))]
        if sorted(captures) != expected:
            raise ValueError("early down projections disagree with the selected schedule")
    return mode, audit


def read_stage(lines, rank, steps, n, sites, mode):
    times = {}
    for line in lines:
        if not line.startswith("CRITICAL_STAGE "):
            continue
        owner, i, *fields = map(int, line.split()[1:])
        if owner != rank or i not in steps or i in times or len(fields) != MESSAGES*2:
            raise ValueError("invalid stage record")
        (_, arm, _, _), t = steps[i]
        staged = [t[2*m+1]+x for m, x in enumerate(fields[::2])]
        if any(not t[2*m+1] <= x <= t[2*m+2] for m, x in enumerate(staged)):
            raise ValueError("stage outside exchange")
        policy = arm if mode == 0 else (3 if arm & 2 else 1) if mode == 2 and arm else 0
        want = {m: doses(j, i % n, policy)[rank] for j, m in enumerate(sites)} if policy else {}
        for m, delay in enumerate(fields[1::2]):
            if delay < want.get(m, 0) or (m not in want and delay):
                raise ValueError("missing or unexpected intervention")
        times[i] = staged, fields[1::2]
    if times.keys() != steps.keys():
        raise ValueError("incomplete stage log")
    return times


def fit(stage, finish, sites):
    """Estimate directional transit floors off the intervention sites.

    All timestamps are from ONE control launch. Each sender-to-receiver
    difference includes its unknown clock offset. Subtracting another
    difference on the same pair cancels that constant, even for asymmetric
    links. A floor is a receiver-completion proxy, not a NIC timestamp.
    """
    other = sorted(set(range(len(stage[0]))) - set(sites))
    if not other or len(stage) != 4 or len(finish) != 4:
        raise ValueError("need four ranks and independent calibration sites")
    return [[min(finish[r][m] - stage[s][m] for m in other) for s in RANKS] for r in RANKS]


def predict(stage, floors, m, shift):
    """Move each input by shift[s] and recompute the latest path.

    A rank needs both its own staging work and all three peer transfers.
    Keep the residual from that rank's observed completion fixed. Return
    four incremental exit times so the next exchange sees the new skew.
    """
    result = []
    for row in floors:
        ready = [stage[s][m] + row[s] for s in RANKS]
        result.append(max(t+d for t, d in zip(ready, shift)) - max(ready))
    return result


def forecast(stage, finish, sites, step, arm):
    floors = fit(stage, finish, sites)
    shift = [0] * 4
    local = {}
    for j, m in enumerate(sites):
        before = mean(shift)
        dose = doses(j, step, arm)
        shift = predict(stage, floors, m, [x+y for x, y in zip(shift, dose)])
        shift = predict(stage, floors, m+1, shift)
        local[m] = mean(shift)-before
        for k in range(m+2, sites[j+1] if j+1 < len(sites) else MESSAGES):
            shift = predict(stage, floors, k, shift)
    return mean(shift), local


def latency(ranks, i, m):
    # Prior completion to completion of the NEXT exchange includes peer
    # recovery, and stops short of the next dose even in the verifier.
    return mean(r[i][1][2*m+4] - r[i][1][2*m] for r in ranks)


def delay_report(ranks, stage, sites, n, engine):
    estimates, bins = defaultdict(list), defaultdict(list)
    for b in range(2, len(ARMS), 4):
        base = (b + ARMS[b:b+4].index(1))*n
        for j in range(n):
            sample = [r[base+j][0] for r in stage]
            finish = [r[base+j][1][2::2] for r in ranks]
            for arm in (2, 3):
                held = (b + ARMS[b:b+4].index(arm))*n+j
                total, local = forecast(sample, finish, sites, j, arm)
                estimates[arm].append(total/MS)
                for k, m in enumerate(sites):
                    ns = max(doses(k, j, arm))
                    elapsed = max(r[held][1][m] for r in stage)
                    effect = latency(ranks, held, m) - latency(ranks, base+j, m)
                    bins[arm, "tail" if m in TAIL else "expert", ns//US].append(
                        (elapsed/US, local[m]/US, effect/US))
    print("Ranks  Region   Dose us    N    Timer us   Pred us    Observed mean / median us")
    for (arm, label, dose), values in sorted(bins.items()):
        timer, pred, observed = zip(*values)
        print(f"{(1 if arm == 2 else 4):5}  {label:7} {dose:7} {len(values):5}",
              f"{mean(timer):10.3f} {mean(pred):9.3f} {mean(observed):11.3f} {median(observed):10.3f}")
    for arm in (2, 3):
        diff = [a-b for a, b in zip(engine[arm], engine[1])]
        print(f"Arm {arm} vs empty graph nodes, ms/step. Model {mean(estimates[arm]):+.4f}",
              f"engine {mean(diff):+.4f}, sweeps", *(f"{v:+.4f}" for v in diff))


def fork_report(ranks, stage, sites, n, engine):
    # Arms 0/2 delay only the bus, arms 1/3 also delay the independent
    # reader or draft gate. Each has its own zero-duration control.
    groups = defaultdict(list)
    for b in range(2, len(ARMS), 4):
        for fork in (0, 1):
            base = (b + ARMS[b:b+4].index(fork))*n
            test = (b + ARMS[b:b+4].index(fork+2))*n
            for j in range(n):
                for k, m in enumerate(sites):
                    region = "Expert" if k < 41 else "Draft" if 218 <= m <= 230 else "Other"
                    for r in RANKS:
                        def parts(i):
                            t = ranks[r][i][1]
                            a, b0, c, d, e = t[2*m:2*m+5]
                            x = stage[r][i][0][m]
                            return b0-a, x-b0, c-x, d-c, e-d, e-a
                        delta = [(y-x)/US for x, y in zip(parts(base+j), parts(test+j))]
                        groups[region, max(doses(k, j, 3))//US, fork].append(delta)
    print("Region   us  Both    Entry    Stage    Peers     Next   Transfer   Total us")
    for (region, ns, fork), values in sorted(groups.items()):
        print(f"{region:8}{ns:3}  {fork:4}", *(f"{mean(v):8.3f}" for v in zip(*values)))
    for fork in (0, 1):
        diff = [x-y for x, y in zip(engine[fork+2], engine[fork])]
        print(f"Hold both branches {fork}, ms/step {mean(diff):+.4f}",
              "sweeps", *(f"{v:+.4f}" for v in diff))


def tile_rows(line, t, arm, ids, m):
    """Reduce CTA clocks to adjacent, disjoint intervals on one GPU."""
    count, *values = map(int, line.split()[4:])
    if count != (len(ids) if arm & 2 else 0) or len(values) != 7*count+3*(arm & 1):
        raise ValueError("malformed expert sample")
    result = {}
    start = t[0]
    incoming = t[2*m]-start
    outgoing = t[2*m+1]-start
    if arm & 1:
        first, ready, done = values[:3]
        if not 0 < first <= ready < done < outgoing:
            raise ValueError("invalid reader clocks")
        result.update(ReaderReady=ready-incoming, ReaderEnd=done-incoming)
        values = values[3:]
    if count:
        if tuple(values[::7]) != ids:
            raise ValueError("instrumented experts differ from reference")
        tiles = list(zip(*(values[k::7] for k in range(1, 7))))
        if any(not 0 < a <= b < c <= e < f < outgoing or not 0 < d <= e
               for a, b, c, d, e, f in tiles):
            raise ValueError("invalid producer or consumer timestamps")
        gate, down = min(values[2::7]), min(values[5::7])
        mid, end = max(values[3::7]), max(values[6::7])
        result.update(Input=gate-incoming, Gate=mid-gate, Join=down-mid,
                      Down=end-down, Reduce=outgoing-end, Total=outgoing-incoming,
                      FirstReady=mid-min(values[3::7]),
                      LastLaunch=mid-max(values[2::7]),
                      ReadyAtHalf=sum(c < (mid+gate)//2 for _, _, c, *_ in tiles)*100000/count,
                      GateWait=gate-min(values[1::7]), DownWait=down-min(values[4::7]))
    return result


def clocks(logs, ranks, n, sites, entries):
    values = defaultdict(list)
    for r, lines in enumerate(logs):
        seen = set()
        for line in lines:
            if not line.startswith("CRITICAL_TILE "):
                continue
            owner, i, j = map(int, line.split()[1:4])
            if owner != r or (i, j) in seen or not 0 <= j < 41 or not 3*n <= i < 6*n:
                raise ValueError("duplicate or unexpected CTA sample")
            seen.add((i, j))
            (_, arm, _, _), t = ranks[r][i]
            ids = entries[i%n][3][j]
            for label, value in tile_rows(line, t, arm, ids, sites[j]).items():
                values[arm, label].append(value / US)
        if len(seen) != 3*n*41:
            raise ValueError("missing CTA observations")
    for arm in (1, 2, 3):
        for (a, k), v in values.items():
            if arm == a:
                print(f"Arm {a} {k:15} mean {mean(v):8.3f} median {median(v):8.3f}",
                      "%" if k == "ReadyAtHalf" else "us")


def short_schedule(graphs, steps, replies, expected):
    if len(replies) != 6:
        raise ValueError("expected conditioning and one diagnostic rotation")
    n = len(expected[1])
    for b, reply in enumerate(replies):
        path = []
        if reply["engine"]["decode_steps"] != n:
            raise ValueError("wrong trial length")
        for i in range(b*n, (b+1)*n):
            (g, arm, a, z), _ = steps[i]
            if arm != ARMS[b]:
                raise ValueError("wrong arm")
            path.append((graphs[g], a, z))
        if b and not same_scalar_work(expected, (reply, path)):
            raise ValueError("different workload from reference")
    return n


def pipe_report(ranks, engine, n, sites):
    # Disjoint expert, reduce, FFN output and following gather. The
    # combined span includes each displaced cost and its adjacent transfer.
    by_arm = defaultdict(list)
    for b in range(2, len(ARMS)):
        costs = [0]*4
        for i in range(n*b, n*(b+1)):
            for rank in ranks:
                t = rank[i][1]
                for m in sites[:41]:
                    for j in range(4):
                        costs[j] += t[2*m+j+1] - t[2*m+j]
        by_arm[ARMS[b]].append([v/(4*n*MS) for v in costs])
    print("Arm     Experts       Sum    Output    Gather     Total    Engine delta ms/step by sweep")
    for arm in RANKS:
        avg = list(map(mean, zip(*by_arm[arm])))
        print(f"{arm:3}", *(f"{v:9.4f}" for v in (*avg, sum(avg))),
              *(f"{x-y:+8.4f}" for x, y in zip(engine[arm], engine[0])))


def profiles(files, logs, ranks, n, sites):
    """Integrate L2 read misses against each GPU's own production windows."""
    totals = defaultdict(lambda: [0]*4)
    windows = {}
    for r, lines in enumerate(logs):
        for line in lines:
            if not line.startswith("CRITICAL_TILE "):
                continue
            _, _, i, j, count, *fields = line.split()
            i, j = int(i), int(j)
            (g, arm, _, _), t = ranks[r][i]
            if not arm & 2:
                continue
            v = list(map(int, fields[3*(arm & 1):]))
            gate = min(v[2::7])+t[0]
            mid = max(v[3::7])+t[0]
            down = min(v[5::7])+t[0]
            end = max(v[6::7])+t[0]
            m = sites[j]
            windows[r, i, j] = (t[2*m], gate+20000, mid-15000, down+15000, end-15000,
                                 t[2*m+1], t[2*m+4])
    owners = {id(rank): r for r, rank in enumerate(ranks)}
    def observe(b, counters, convert, steps, lo, n):
        arm = ARMS[b]
        if not arm & 2:
            return
        for i in range(lo+1, lo+n-2):
            for j in range(41):
                ts = windows[owners[id(steps)], i, j]
                points = [convert(t) for t in ts]
                if any(z <= a for a, z in zip(points, points[1:])):
                    raise ValueError("overlapping counter windows")
                for k, (a, z) in enumerate(zip(points, points[1:])):
                    values = totals[arm, k]
                    values[0] += z-a
                    for u, shift in enumerate((0, -5000, 5000)):
                        values[u+1] += counters.at(z+shift)-counters.at(a+shift)
    result = read_misses(logs, files, ranks, n, 1, observe=observe, replies=6)
    for b, v in result.items():
        print(f"Arm {ARMS[b]} full burst L2 read misses {v[0]/1e9:.4f} GB/step")
    labels = ("Start", "Gate body", "Handoff", "Down body", "End", "Through gather")
    for (arm, k), (elapsed, *counts) in sorted(totals.items()):
        rates = [v/elapsed for v in counts]
        print(f"Arm {arm} {labels[k]:16} {elapsed/(4*(n-3)*MS):7.4f} ms/step",
              f"{rates[0]:6.2f} GB/s ({min(rates):.2f} to {max(rates):.2f})")


def gather_sites(layout):
    _, rows, sizes = layout
    main = tuple(i for i, size in enumerate(sizes[:216]) if size in (-1600*rows, -1728*rows))
    draft = tuple(i for i in range(216, MESSAGES) if sizes[i] == -4800)
    if len(main) != 42 or draft != (218, 221, 224, 227, 230):
        raise ValueError("unexpected low gather shape")
    return main, draft


def admission_report(ranks, stage, engine, n, layout):
    for name, ids in zip(("Target", "Draft"), gather_sites(layout)):
        print(name, "ms/step. Low input, stage, through delivery, attention, reduction, combined")
        costs = defaultdict(list)
        for b in range(2, len(ARMS)):
            totals = [0]*5
            for r in RANKS:
                for i in range(n*b, n*(b+1)):
                    t = ranks[r][i][1]
                    for m in ids:
                        a, x, y, z, d = t[2*m:2*m+5]
                        s = stage[r][i][0][m]
                        for k, v in enumerate((x-a, s-x, y-s, z-y, d-z)):
                            totals[k] += v
            costs[ARMS[b]].append([c/(4*n*MS) for c in totals])
        for a in RANKS:
            row = tuple(map(mean, zip(*costs[a])))
            print(f"Arm {a}", *(f"{v:8.4f}" for v in (*row, sum(row))))
    for a in (1, 2, 3):
        print(f"Arm {a} engine ms/step vs original by sweep",
              *(f"{x-y:+.4f}" for x, y in zip(engine[a], engine[0])))


def native_deltas(calls):
    if len(calls) != len(ARMS)-2:
        raise ValueError("incomplete native comparison")
    result = []
    for i in range(0, len(calls), 2):
        x, y = calls[i:i+2]
        if ARMS[i+2] % 2 == ARMS[i+3] % 2:
            raise ValueError("unpaired native comparison")
        result.append(y-x if ARMS[i+2] % 2 else x-y)
    return result


def native_regions(graphs, ranks, n):
    """Find any cost displaced outside the expert grids on the paired GPU clocks."""
    from spec_regions import regions
    groups = {g: list(regions(intervals(*graphs[g]))) for g in range(4)}
    replies, target = [], []
    for b in range(2, len(ARMS)):
        totals = Counter()
        exchange = 0
        for rank in ranks:
            for k in range(b*n, (b+1)*n):
                (g, _, _, _), ticks = rank[k]
                if 1 <= k % n < n-2:
                    exchange += sum(ticks[2*m+2]-ticks[2*m+1] for m in range(216))
                for key, a, z in groups[g]:
                    totals[key] += ticks[z] - ticks[a]
                if k > b*n:
                    totals["Gaps"] += ticks[0] - rank[k-1][1][-1]
        if sum(totals.values()) != sum(r[(b+1)*n-1][1][-1]-r[b*n][1][0] for r in ranks):
            raise ValueError("native GPU intervals do not cover the burst")
        replies.append(totals)
        target.append(exchange/(4*(n-3)*MS))
    print("Paired GPU ms/step saved, including both edge steps")
    print("Region              Mean   Median     Min     Max  Wins")
    for key in replies[0]:
        gains = native_deltas([c[key]/(4*n*MS) for c in replies])
        print(f"{key:16} {mean(gains):+7.4f} {median(gains):+7.4f}",
              f"{min(gains):+7.4f} {max(gains):+7.4f} {sum(x > 0 for x in gains):5}")
    # Use the same interior positions as spec_counters.py for this
    # overlapping view. These intervals are included in the regions above.
    gains = native_deltas(target)
    print("Target exchanges alone, interior ms/step saved by pair",
          *(f"{v:+.4f}" for v in gains), f"mean {mean(gains):+.4f}")


def progress_hits(logs, ranks, n, entries):
    totals = defaultdict(lambda: [0, 0])
    for r, lines in enumerate(logs):
        seen = set()
        for line in lines:
            if not line.startswith("CRITICAL_HIT "):
                continue
            owner, i, *counts = map(int, line.split()[1:])
            if owner != r or i in seen or i not in ranks[r] or len(counts) != 82:
                raise ValueError("invalid early consumer record")
            seen.add(i)
            arm = ranks[r][i][0][1]
            for ids, tries, misses in zip(entries[i%n][3], counts[::2], counts[1::2]):
                if (tries != 48*(len(ids) if arm == 3 else 4) or not 0 <= misses <= tries
                        or arm == 1 and misses != tries):
                    raise ValueError("invalid consumer coverage")
                totals[arm][0] += tries
                totals[arm][1] += misses
        if seen != {i for i, ((_, arm, _, _), _) in ranks[r].items() if arm}:
            raise ValueError("missing consumer count")
    for arm in sorted(totals):
        tries, missed = totals[arm]
        print(f"Arm {arm} attempted {tries:,}, deferred {missed:,}, early {100*(1-missed/tries):.3f}%")


def analyze(root, reference, wire=None, validation=None, counters=None):
    binary = identity(root)
    if not binary:
        raise ValueError("missing process snapshots")
    graphs, ranks = report(root, reference, ["series.json"], True, check_only=True)
    replies = phases(root/"series.json")
    if len(replies) == 6:
        if not wire:
            raise ValueError("clock and numerical runs require --wire")
        expected, entries, _ = load(wire, reference, wire=True)
        n = short_schedule(graphs, ranks[0], replies, expected)
    else:
        n = len(check_schedule(graphs, ranks[0], replies))
    names = intervals(*graphs[0])
    sites = tuple(m for m in range(216) if names[2*m] == "Experts") + TAIL
    if len(sites) != 50:
        raise ValueError("wrong expert layout")
    logs = [last_session(root/f"serve_r{r}.log").splitlines() for r in RANKS]
    modes = set()
    for r, lines in enumerate(logs):
        check_hybrid_counts(lines, r, graphs)
        modes.add(markers(lines, r, graphs))
    if len(modes) != 1:
        raise ValueError("ranks disagree on experiment")
    (mode, audit), = modes
    if counters and mode != 1:
        raise ValueError("counters require the product clock run")
    if validation and mode < 3:
        raise ValueError("unexpected validation run")
    if (len(replies) == 6) != bool(mode == 1 or audit):
        raise ValueError("wrong number of rotations")
    stage = [read_stage(logs[r], r, ranks[r], n, sites, mode) for r in RANKS]
    if audit:
        if mode not in (3, 4, 5, 6) or validation:
            raise ValueError("unexpected numerical observers")
        for r in RANKS:
            audit_checks(logs[r], r, ranks[r], n, [e[3] for e in entries])
        if mode == 5:
            words = sum(-layout[2][m] for layout, _, _ in expected[1]
                        for group in gather_sites(layout) for m in group)*4*3
        else:
            words = sum(layout[1] for layout, _, _ in expected[1])*4*3*41*1536*2
        print(root.name, f"{words:,} 16-bit words identical, all route lists match wire")
        if mode == 4:
            progress_hits(logs, ranks, n, entries)
        return binary, mode, expected, entries
    if any(s.startswith(("INTERVAL_ROUTE ", "INTERVAL_CHECK ")) for log in logs for s in log):
        raise ValueError("numerical observers during timing")
    if mode in (3, 4, 5, 6):
        if not validation or not binary:
            raise ValueError("pipeline requires --validation with rank snapshots")
        result = analyze(validation, reference, wire)
        if not result:
            raise ValueError("expected an audit log for validation")
        sha, schedule, expected, entries = result
        path = check_schedule(graphs, ranks[0], replies)
        if binary != sha or schedule != mode or not same_scalar_work(expected, (replies[1], path)):
            raise ValueError("different audit binary, mode or workload")
    engine, burst = defaultdict(list), defaultdict(list)
    for b in range(2, len(replies)):
        engine[ARMS[b]].append(replies[b]["engine"]["step_ms"]/n)
        burst[ARMS[b]].append(complete_ms(ranks, b, n)/n)
    print(root.name, binary, "mode", mode, "steps", n)
    for a in RANKS:
        print(f"Arm {a} engine {mean(engine[a]):.4f} ms/step, GPU burst {mean(burst[a]):.4f}")
    if mode == 1:
        clocks(logs, ranks, n, sites, entries)
        if counters:
            profiles(counters, logs, ranks, n, sites)
    if mode == 0:
        delay_report(ranks, stage, sites, n, engine)
    if mode == 2:
        fork_report(ranks, stage, sites, n, engine)
    if mode == 6:
        paired = [replies[j]["engine"]["step_ms"]/n for j in range(2, len(replies))]
        gains = native_deltas(paired)
        print("Native gain ms/step in adjacent pairs", *(f"{g:+.4f}" for g in gains),
              f"mean {mean(gains):+.4f} median {median(gains):+.4f}")
        native_regions(graphs, ranks, n)
    if mode == 5:
        admission_report(ranks, stage, engine, n, graphs[0])
    if mode in (3, 4, 6):
        pipe_report(ranks, engine, n, sites)
        if mode == 4:
            progress_hits(logs, ranks, n, entries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--wire", type=Path)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--counters", nargs=4, type=Path)
    args = parser.parse_args()
    analyze(args.root, args.reference, args.wire, args.validation, args.counters)
