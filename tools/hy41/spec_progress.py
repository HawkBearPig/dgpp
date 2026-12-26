#!/usr/bin/env python3
"""Join an independent SM progress probe and optional host loads to TP4 DFly exchanges."""

import argparse
from array import array
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from typing import NamedTuple

from spec_bounds import TARGET, bounds
from spec_report import MESSAGES, intervals, phases, same_scalar_work
from spec_skew import difference
from spec_transport import checked_traces

RANKS = range(4)
REDUCTIONS = ("AttnSum", "LatentSum")


class Progress(NamedTuple):
    mhz: float
    arithmetic: float
    read: float
    period: float


class Series(NamedTuple):
    times: array
    cycles: array
    arithmetic: array
    reads: array

    def inside(self, start, end):
        """Keep complete sample periods only. An interval can be shorter than one sample."""
        i = bisect_left(self.times, start)
        j = bisect_right(self.times, end) - 1
        if i >= j:
            return None
        ns = self.times[j] - self.times[i]
        return Progress((self.cycles[j] - self.cycles[i]) * 1000 / ns,
                        sum(self.arithmetic[i:j]) / (j - i),
                        sum(self.reads[i:j]) / (j - i), ns / (j - i))


def parse(lines, rank, steps):
    result = {}
    for line in lines:
        if not line.startswith("PROGRESS "):
            continue
        _, r, step, first, last, count, raw = line.split(maxsplit=6)
        i, n = int(step), int(count)
        if (int(r) != rank or i <= 0 or i not in steps or i in result or int(first) != int(last)
                or not 2 <= n < 32768):
            raise ValueError(f"invalid probe identity, SM migration or truncated step {i}")
        data = array("Q", map(int, raw.split()))
        if len(data) != 4 * n:
            raise ValueError(f"incomplete probe at step {i}")
        s = Series(*(data[c::4] for c in range(4)))
        ticks = steps[i][1]
        if (s.times[0] > ticks[1] or s.times[-1] < ticks[-2] or
                any(s.times[k] + s.arithmetic[k] + s.reads[k] > s.times[k+1] or
                    s.cycles[k] >= s.cycles[k+1] for k in range(n-1)) or
                not min(s.reads) or not min(s.arithmetic)):
            raise ValueError(f"unordered probe or missing exchange coverage at step {i}")
        result[i] = s
    # The first conditioning launch can include lazy initialization. Skip only that launch.
    if set(result) != set(steps) - {0}:
        raise ValueError(f"missing probe steps on rank {rank}")
    return result


class Window(NamedTuple):
    start: float
    end: float
    mode: str
    rate: float


def windows(lines, clock, guard_ns=2_000_000):
    """Intersect the workers' measured windows before admitting a local GPU interval."""
    groups = defaultdict(dict)
    for line in lines:
        idx, cpu, mode, start, end, size = line.split()
        i, c, a, b, n = map(int, (idx, cpu, start, end, size))
        if (c < 0 or c in groups[i] or mode not in ("I", "C", "M") or
                b <= a or n < 0 or (mode == "I") != (n == 0)):
            raise ValueError("invalid CPU window")
        groups[i][c] = (mode, a, b, n / (b - a))
    if not groups or sorted(groups) != list(range(len(groups))) or guard_ns < 0:
        raise ValueError("missing CPU windows or invalid guard")
    spans = []
    prev = 0
    for i in range(len(groups)):
        modes, starts, ends, rates = zip(*groups[i].values())
        if (groups[i].keys() != groups[0].keys() or len(set(modes)) != 1 or
                min(starts) < prev or min(ends) - max(starts) <= 2 * guard_ns):
            raise ValueError("unsynchronized CPU windows")
        prev = max(ends)
        spans.append(Window(clock.convert(max(starts) + guard_ns),
                            clock.convert(min(ends) - guard_ns), modes[0], sum(rates)))
    if {w.mode for w in spans} != set("ICM"):
        raise ValueError("need idle, cached and streaming CPU windows")
    return spans


def load(root, reference, pressure):
    samples, spans = [], []

    def inspect(r, steps, clock, raw):
        samples.append(parse(raw.splitlines(), r, steps))
        if not r and pressure:
            spans.extend(windows((root / "pressure").read_text().splitlines(), clock))

    n, graphs, ranks, transport = checked_traces(root, reference, inspect)
    if n < 4:
        raise ValueError("need two successive interior launches")
    start = len(ranks[0]) - n
    phase, = phases(root / "free1.json")
    path = []
    for i in range(start, start + n):
        g, _, a, b = ranks[0][i][0]
        path.append((graphs[g], a, b))
    print(f"{n-3} complete interior steps. All {4 * (len(ranks[0])-1)} probes cover all exchanges.")
    return (phase, path), ranks, transport, samples, spans


def describe(root, reference, threshold):
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    (_, path), ranks, transport, samples, _ = load(root, reference, False)
    host = []
    observations = defaultdict(list)
    cases = Counter()
    start = len(ranks[0]) - len(path)
    for i in range(start + 1, len(ranks[0]) - 2):
        names = intervals(*path[i-start][0])
        ticks = [rank[i][1][:2*TARGET+1] for rank in ranks]
        for node in range(1, TARGET):
            j = 2*node + 1
            d = difference([t[j-1:j+2] for t in ticks])
            r = d.rank
            selected = d.lead >= threshold * 1000
            if selected:
                skew = bounds(ticks, node, r, 8, 1000)
                idx = i * MESSAGES + node
                prev, cur = transport[r][idx-1:idx+1]
                host.append((skew.margin.low, d.preceding, max(prev.posts) - prev.done,
                             cur.ready - cur.stage, max(cur.posts) - cur.ready))
            if names[j] not in REDUCTIONS:
                continue
            label = names[j], "tail" if selected else "other"
            cases[label] += 1
            probes = [samples[h][i].inside(t[j-1], t[j]) for h, t in enumerate(ticks)]
            if None in probes:
                continue
            peers = [v for h, v in enumerate(probes) if h != r]
            observations[label].append((probes[r], Progress(*map(mean, zip(*peers)))))
    print(f"Excluding graph starts. {len(host)} local leads ≥{threshold} µs. "
          f"{sum(v[0] > 0 for v in host)} bounded latest with ±8 neighbors and 1 µs slack.")
    if host:
        _, before, post, notice, issue = zip(*host)
        print(f"Mean extra preceding work {mean(before)/1e3:.2f} µs. "
              f"Latest previous post return minus previous GPU exit {max(post)/1e3:.2f} µs.")
        print(f"Current max ready minus stage {max(notice)/1e3:.2f} µs, "
              f"max last post return minus ready {max(issue)/1e3:.2f} µs.")
    print("Probe means by exchange. Shortest local exchange vs mean of peers. Complete periods only.")
    print("Group       Case    Paired/All    SM MHz       Arithmetic ns    Read ns      Period ns")
    for key, count in sorted(cases.items()):
        pairs = observations[key]
        print(f"{key[0]:11} {key[1]:5} {len(pairs):6}/{count:<6}", end="")
        if pairs:
            selected, peers = zip(*pairs)
            for left, right in zip(zip(*selected), zip(*peers)):
                print(f" {mean(left):6.0f}/{mean(right):<6.0f}", end="")
        print()


class Observation(NamedTuple):
    us: float
    excess: float
    read: float
    arithmetic: float
    late: int


def exposure(spans, a, b):
    """Use rank zero's local endpoints only, including the actual delivery."""
    return next((w.mode for w in spans if w.start <= a <= b <= w.end), None)


def controlled(root, reference):
    work, ranks, _, probes, spans = load(root, reference, True)
    path = work[1]
    offset = len(ranks[0]) - len(path)
    data = {}
    steps = {}
    first = ranks[0][offset+1][1][0]
    last = ranks[0][len(ranks[0])-2][1][0]
    active = [w for w in spans if first <= w.start and w.end <= last]
    if {w.mode for w in active} != set("ICM"):
        raise ValueError("need a complete window per condition inside measured steps")
    print("Mean CPU operand GB/s for windows wholly inside decode",
          *(f"{m}={mean(w.rate for w in active if w.mode == m):.2f}" for m in "ICM"))
    for i in range(offset + 1, len(ranks[0]) - 2):
        names = intervals(*path[i-offset][0])
        ticks = [rank[i][1] for rank in ranks]
        mode = exposure(spans, ticks[0][0], ranks[0][i+1][1][0])
        if mode:
            steps[i-offset] = mode, mean(rank[i+1][1][0] - t[0]
                                         for rank, t in zip(ranks, ticks)) / 1e6
        for j in range(3, 2*TARGET+1, 2):
            if names[j] not in REDUCTIONS:
                continue
            times = [t[j-1:j+2] for t in ticks]
            a, b, c = times[0]
            mode = exposure(spans, a, c)
            if not mode:
                continue
            p = probes[0][i].inside(a, b)
            if p is None:
                continue
            d = difference(times)
            row = Observation(mean(z-x for x, _, z in times) / 1e3,
                              ((b-a) - median(y-x for x, y, _ in times[1:])) / 1e3,
                              p.read, p.arithmetic, int(d.rank == 0 and d.lead >= 50000))
            data[i-offset, j, names[j]] = mode, row
    return work, data, steps


def paired(records):
    """One of each condition at a fixed cursor and node, independent of clock offsets."""
    if len(records) != 3:
        raise ValueError("need three rotations")
    for key in sorted(set.intersection(*map(set, records))):
        modes = dict(run[key] for run in records)
        if set(modes) == set("ICM"):
            yield key, tuple(modes[m] for m in "ICM")


def compare(roots, reference):
    runs = [controlled(root, reference) for root in roots]
    if any(not same_scalar_work(runs[0][0], work) for work, *_ in runs[1:]):
        raise ValueError("different speculative work in rotations")
    groups = defaultdict(list)
    for (_, _, name), rows in paired([data for _, data, _ in runs]):
        groups[name].append(rows)
    print("Matched exchanges. Completion from previous exit is averaged over ranks.")
    print("Group       Mode Pairs   Full µs   Rank 0 excess µs  Read ns  Arithmetic ns  Leads ≥50 µs")
    for name in REDUCTIONS:
        if not groups[name]:
            raise ValueError(f"no matched positions for {name}")
        for m, rows in zip("ICM", zip(*groups[name])):
            us, excess, read, arithmetic, late = zip(*rows)
            print(f"{name:11} {m:4} {len(rows):5} {mean(us):9.2f} {mean(excess):18.2f}"
                  f" {mean(read):8.1f} {mean(arithmetic):14.1f} {sum(late):13}")
    steps = [row for _, row in paired([data for _, _, data in runs])]
    print(f"{len(steps)} complete matched step intervals, mean ms per step",
          *(f"{m}={mean(vals):.3f}" for m, vals in zip("ICM", zip(*steps))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    parser.add_argument("--reference", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--threshold-us", type=int, default=50)
    mode.add_argument("--pressure", action="store_true", help="three CPU load rotations on rank zero")
    args = parser.parse_args()
    if args.pressure:
        if len(args.roots) != 3:
            parser.error("supply three CPU load rotations")
        compare(args.roots, args.reference)
    else:
        for directory in args.roots:
            print(directory.name)
            describe(directory, args.reference, args.threshold_us)
