#!/usr/bin/env python3
"""Cross-check network and local matrix replays against the observed DFly path."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean

from replay_report import last_session
from spec_report import intervals, phases, same_scalar_work
from spec_stream import amounts, load, ORDER

NAMES = ("Serial", "Gated", "Routed", "Independent")


def occupancy(total, flat, groups, serial=False, *, due=(), routed=(), chain=0, bins=()):
    """The intersection of bus windows and reader grid envelopes, in local GPU time."""
    if len(flat) != 2 * (239 + groups) or total <= 0:
        raise ValueError("missing network or worker timestamps")
    work = flat[2*239:]
    wire = flat[:2*239]
    for seq in (work, wire):
        if not seq or not 0 <= seq[0] or seq[-1] > total or sorted(seq) != seq:
            raise ValueError("unbounded or disordered timestamps")
    read_ns = sum(t-s for s, t in zip(work[::2], work[1::2]))
    wire_ns = sum(t-s for s, t in zip(wire[::2], wire[1::2]))
    both, j = 0, 0
    for s, t in zip(wire[::2], wire[1::2]):
        while j < len(work) and work[j+1] <= s:
            j += 2
        k = j
        while k < len(work) and work[k] < t:
            both += max(0, min(work[k+1], t) - max(work[k], s))
            k += 2
    neither = total - read_ns - wire_ns + both
    if (min(read_ns, wire_ns) <= 0 or neither < 0 or both > min(wire_ns, read_ns)
            or (serial and both)):
        raise ValueError("invalid interval overlap")
    # Gated alternates 42 fixed ranges with exactly 41 expert ranges.
    # It has no bus edges inside those odd-numbered groups.
    cuts = tuple(zip(work[2::4], work[3::4])) if groups == 83 else ()
    if due:
        if len(due) != groups or len(routed) != 41:
            raise ValueError("incomplete deadline evidence")
        expert_times = []
        for code, start, stop in zip(due, work[::2], work[1::2], strict=True):
            m, concurrent = divmod(code, 2)
            prior = m - 1 - concurrent
            if (not 0 <= m <= 239 or (m < 239 and stop > wire[2*m])
                    or (prior >= 0 and start < wire[2*prior+1])):
                raise ValueError("matrix read outside allowed wire range")
            if m in routed:
                if concurrent:
                    raise ValueError("early selected-expert read")
                expert_times.append((start, stop))
        if len(expert_times) != 41:
            raise ValueError("missing or split expert reads")
        cuts = tuple(expert_times)
    if chain:
        if (chain not in (1, 2, 3) or due or not bins or len(bins) != groups or len(routed) != 41 or
                sorted(set(bins)) != list(bins) or not 0 <= bins[0] <= bins[-1] <= 239):
            raise ValueError("invalid chain layout")
        pairs = dict(zip(bins, zip(work[::2], work[1::2]), strict=True))
        for m, (start, stop) in pairs.items():
            if (m in routed or chain >= 2) and m < 239 and stop > wire[2*m]:
                raise ValueError("outgoing exchange started before its required reads")
            prior = m-1 if m in routed else m-2 if chain == 3 else -1
            if prior >= 0 and start < wire[2*prior+1]:
                raise ValueError("read preceded its required exchange")
        if not set(routed) <= pairs.keys():
            raise ValueError("missing routed range")
        cuts = tuple(pairs[m] for m in sorted(routed))
    if cuts and routed:
        for m, (a, b) in zip(sorted(routed), cuts, strict=True):
            if not 0 < m < 216 or a < wire[2*m-1] or b > wire[2*m]:
                raise ValueError("expert reads outside their own gather and sum")
    if cuts and any(a < t and b > s for a, b in cuts for s, t in zip(wire[::2], wire[1::2])):
        raise ValueError("wire activity during a gated expert read")
    return total, read_ns, wire_ns, both, wire_ns-both, neither, cuts


def reserved_bytes(bin_index, size):
    # The two later draft gate/up pairs each read only the second
    # 4,608 bytes of every packed row. Each disjoint row suffix has
    # its own strip. The deadline cap charges the entire strip slot.
    if bin_index in (235, 237):
        if size != 2*768*4608:
            raise ValueError("unexpected draft correction row layout")
        return 2*768*16384
    return (size+16383)//16384*16384


def exposed_by_message(flat, due, expected):
    """Only the first fixed-weight batch can overlap its incoming message."""
    wire = flat[:478]
    uncovered = [b-a for a, b in zip(wire[::2], wire[1::2])]
    for code, start, stop in zip(due, flat[478::2], flat[479::2], strict=True):
        m, concurrent = divmod(code, 2)
        if concurrent:
            a, b = wire[2*m-2:2*m]
            uncovered[m-1] -= max(0, min(b, stop) - max(a, start))
    if min(uncovered) < 0 or sum(uncovered) != expected:
        raise ValueError("message overlap does not reconcile")
    return uncovered


def wire_times(lines, rank, n, residual=None, *, chains=False):
    layouts, steps, samples, schedules = {}, {}, {}, {}
    routes, fixed = {}, {}
    bins = {}
    for line in lines:
        if line.startswith("WIRE_CHAINS "):
            owner, graph, *values = map(int, line.split()[1:])
            if not chains or owner != rank or graph in bins:
                raise ValueError("unexpected chain replay, use spec_chains.py for this experiment")
            bins[graph] = values
        elif line.startswith("STREAM_ROUTE "):
            owner, graph, layer, at = map(int, line.split()[1:])
            routes.setdefault(graph, set()).add(at)
        elif line.startswith("STREAM_FIXED "):
            owner, graph, *values = map(int, line.split()[1:])
            fixed[graph] = values
        elif line.startswith("WIRE_DUE "):
            owner, graph, arm, cap, split, *codes = map(int, line.split()[1:])
            if (owner != rank or arm not in (2, 3) or cap != (18 if arm == 3 else 0)
                    or (graph, arm) in schedules or not 0 <= split <= 239):
                raise ValueError("unexpected deadline plan")
            schedules[graph, arm] = split, tuple(codes)
        elif line.startswith("WIRE_LAYOUT "):
            owner, graph, words, blocks, regs, threads, *groups = map(int, line.split()[1:])
            if chains:
                if (owner != rank or graph in layouts or graph not in bins or words <= 0 or
                        groups != [83]+[len(bins[graph])]*3 or
                        (blocks, regs, threads) not in ((192, 40, 256), (192, 40, 512))):
                    raise ValueError("invalid chain resources or groups")
                layouts[graph] = (words, blocks, regs, threads, *groups)
                continue
            expected = [83, 42, 1]
            if (graph, 2) in schedules and (graph, 3) in schedules:
                a, b = (schedules[graph, j] for j in (2, 3))
                if a[0] or b[0] <= 0 or len(a[1])+b[0] != len(b[1]):
                    raise ValueError("invalid lookahead split")
                expected = [83, len(a[1]), len(b[1])]
            if (owner != rank or graph in layouts or min(words, blocks, regs, threads) <= 0
                    or len(groups) != 4 or groups[1:] != expected or not 216 <= groups[0] <= 240):
                raise ValueError("invalid wire graph layout")
            layouts[graph] = (words, blocks, regs, threads, *groups)
        elif line.startswith("STREAM_TRIAL "):
            _, owner, i, graph, _ = line.split(maxsplit=4)
            if int(owner) != rank or int(i) in steps:
                raise ValueError("unexpected local trial")
            steps[int(i)] = int(graph)
        elif line.startswith("WIRE_TRIAL "):
            owner, i, graph, arm, errors, total, *clocks = map(int, line.split()[1:])
            if (owner != rank or errors or graph not in layouts or (i, arm) in samples
                    or arm not in range(4)):
                raise ValueError("invalid network sample")
            codes = schedules.get((graph, arm), (0, ()))[1]
            samples[i, arm] = graph, occupancy(
                total, clocks, layouts[graph][4+arm], not chains and arm == 0,
                due=codes, routed=routes.get(graph, ()), chain=arm if chains else 0,
                bins=bins.get(graph, ()))
            if codes and residual is not None:
                raw = exposed_by_message(clocks, codes, samples[i, arm][1][4])
                residual[arm].append((i % n, raw))
    if set(layouts) != set(range(4)) or set(steps) != set(range(n, 5*n)) or len(samples) != n*16:
        raise ValueError("incomplete replay")
    if chains:
        if schedules or set(bins) != set(layouts):
            raise ValueError("missing or mixed chain schedules")
        for graph in layouts:
            if (graph not in fixed or graph not in routes or
                    bins[graph] != [m for m, size in enumerate(fixed[graph])
                                    if size or m in routes[graph]]):
                raise ValueError("different chain and matrix ranges")
    if schedules:
        if set(schedules) != {(g, a) for g in layouts for a in (2, 3)}:
            raise ValueError("missing deadline plan")
        for g, arm in schedules:
            split, codes = schedules[g, arm]
            expected = []
            for m, size in enumerate(fixed[g]):
                if size or m in routes[g]:
                    expected.append(2*m + int(bool(m) and m not in routes[g]))
                    if arm == 3 and reserved_bytes(m, size) > 18*1024**2:
                        expected.append(2*m)
            if codes != tuple(expected):
                raise ValueError("deadline plan differs from matrix or route positions")
    results = []
    for i, graph in sorted(steps.items()):
        expected = ORDER[(i//n - 1 + i%n) % 4]
        if (tuple(a for k, a in samples if k == i) != expected or
                any(samples[i, a][0] != graph for a in range(4))):
            raise ValueError("network graph or rotation differs from local trial")
        results.append([samples[i, a][1] for a in range(4)])
    return layouts, results


def partition(total, cuts, bins):
    """Divide a complete clock or payload at both ends of each expert interval."""
    if len(cuts) != 41 or len(bins) != 41:
        raise ValueError("incomplete expert partition")
    values = Counter()
    previous = 0
    for i, (a, b) in enumerate(cuts):
        if not previous <= a < b <= total:
            raise ValueError("invalid expert interval")
        if not i:
            section = "Opening"
        elif bins[i]-bins[i-1] == 5:
            section = "Five exchanges"
        elif bins[i]-bins[i-1] == 7:
            section = "Seven exchanges"
        else:
            raise ValueError("unexpected inter-expert interval")
        values[section] += a-previous
        values["Expert intervals"] += b-a
        previous = b
    values["Tail"] += total-previous
    if sum(values.values()) != total:
        raise ValueError("non-conserving partition")
    return values


def budget(entries, observed, ranks, name="Gated"):
    """Measure between consecutive expert intervals on each independent clock."""
    n = len(entries)
    if len(ranks) != 4 or len(observed) != n*16:
        raise ValueError("incomplete TP4 budget")
    demand, live, replay = Counter(), Counter(), Counter()
    for k, entry in enumerate(entries):
        imm, dyn = amounts(entry)
        bins = [i for i, size in enumerate(dyn) if size]
        if len(bins) != 41 or any(imm[i] for i in bins):
            raise ValueError("expected isolated expert demand")
        offset = 0
        cuts = []
        for fixed, expert in zip(imm, dyn):
            offset += fixed
            if expert:
                cuts.append((offset, offset+expert))
                offset += expert
        demand.update(partition(offset, cuts, bins))
        for r in ranks:
            t = r[n+k][1]
            edges = [(t[i*2]-t[0], t[i*2+1]-t[0]) for i in bins]
            live.update(partition(t[-1]-t[0], edges, bins))
            if k+1 < n:
                live["Gaps"] += r[n+k+1][1][0] - t[-1]
        for row in observed[k::n]:
            replay.update(partition(row[0], row[-1], bins))
    if sum(live.values()) != sum(r[2*n-1][1][-1] - r[n][1][0] for r in ranks):
        raise ValueError("live full-burst mismatch")
    print("Mean matched ms/step. Opening and tail include the first and last graph edges.")
    print(f"Partition             GB     Live {name:>7}  Difference")
    for key in ("Opening", "Expert intervals", "Five exchanges", "Seven exchanges", "Tail",
                "Gaps", "Total"):
        payload, real, oracle = ((sum(c.values()) if key == "Total" else c[key]) / (n*scale)
                                 for c, scale in ((demand, 1), (live, 4), (replay, 16)))
        print(f"{key:18} {payload/1e9:6.3f} {real/1e6:8.3f} {oracle/1e6:7.3f}"
              f" {(real-oracle)/1e6:11.3f}")


def analyze(root, reference, paired=None):
    sig, entries, local = load(root, reference, wire=True)
    n = len(local)
    layout = None
    observations = [[] for _ in range(4)]
    residual = {2: [], 3: []}
    for rank in range(4):
        log = last_session(root / f"serve_r{rank}.log")
        layout_r, rows = wire_times(log.splitlines(), rank, n, residual)
        if layout is not None and layout_r != layout:
            raise ValueError("different worker, message or graph sizes across ranks")
        layout = layout_r
        for arms in rows:
            for arm, times in enumerate(arms):
                observations[arm].append(times)
    payload = sum(sum(map(sum, amounts(entry))) for entry in entries) / n
    print(f"{root.name}  {n} steps x 4 ranks x 4 rotations. Verified "
          f"{n*4*4*4*239:,} deliveries. Mean principal payload {payload/1e9:.6f} GB/step.")
    if len({v[1:] for v in layout.values()}) != 1:
        raise ValueError("inconsistent launch or resource configuration")
    _, workers, regs, threads, *groups = layout[0]
    print(f"{workers} blocks x 128 threads, {regs} registers/thread, up to {threads} bus threads.")
    print("Mean ms/step per GPU. Read is the union of grid envelopes. Wire is bus entry to "
          "last block completion. Both is their intersection.")
    print("Arm           Groups   Local      Net    Read    Wire    Both  WireOnly Neither  GB/s")
    names = NAMES if groups[-1] == 1 else ("Serial", "Gated", "OneAhead", "Bound18")
    for arm, name in enumerate(names):
        time = mean(sample[arm] for sample in local)
        row = tuple(map(mean, list(zip(*observations[arm]))[:6]))
        print(f"{name:13} {groups[arm]:6} {time/1e6:7.3f}",
              *(f"{t/1e6:7.3f}" for t in row[:6]), f"{payload/row[0]:6.2f}")
    if names != NAMES:
        labels = [intervals(*shape)[1::2] for shape, _, _ in sig[1]]
        print("Bus ms/step outside all reader envelopes by incoming message.")
        for arm, readings in residual.items():
            totals = Counter()
            for k, raw in readings:
                for label, ns in zip(labels[k], raw, strict=True):
                    totals[label] += ns
            print(f"{names[arm]:9}", *(f"{label} {ns/len(readings)/1e6:.4f}"
                                      for label, ns in totals.most_common()))
    if paired:
        from spec_counters import unprofiled
        other, ranks = unprofiled(paired, phases(reference/"free1.json")[0])
        if not same_scalar_work(sig, other):
            raise ValueError("unmatched production path")
        for arm in ([1] if names == NAMES else [1, 2, 3]):
            budget(entries, observations[arm], ranks, names[arm])
    return sig, entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--paired", type=Path, help="matched spec_trace counter boot")
    args = parser.parse_args()
    first = None
    for root in args.roots:
        sig, entries = analyze(root, args.reference, args.paired)
        if first and (not same_scalar_work(first[0], sig) or first[1] != entries):
            raise ValueError("unmatched verification paths, matrix demand or selected experts")
        first = sig, entries


if __name__ == "__main__":
    main()
