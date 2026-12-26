"""Account for complete speculative steps and check late arrivals in live rotations."""

from collections import Counter, defaultdict
from math import isclose
from statistics import mean
from typing import NamedTuple

from spec_bounds import TARGET, bounds
from spec_report import intervals
from spec_skew import Difference, difference
from spec_staged import ARMS


def transitions(shape, groups):
    """Split each of the 40 intervals at the same four dependency boundaries."""
    names = intervals(*shape)
    for key, start, end in groups:
        if key not in ("Five sliding", "Five indexed", "Seven exchanges"):
            yield key, start, end
            continue
        if (names[start:start+3] != ["LatentSum", "FFNOutput", "OutGather"] or
                names[end-6:end-4] != ["LowQKV", "LowGather"] or
                names[end-4] not in ("Indexed", "Sliding") or
                names[end-3:end] != ["AttnSum", "FFNInput", "InGather"]):
            raise ValueError("unexpected inter-expert dependency order")
        yield (key, "Output"), start, start+3
        if end-start == 13:
            yield (key, "Extra"), start+3, end-6
        yield (key, "Low"), end-6, end-5
        yield (key, "Attention"), end-5, end-3
        yield (key, "Reduction"), end-3, end-2
        yield (key, "Input"), end-2, end


def regroup(values):
    """Preserve original whole-step totals and also aggregate across layer types."""
    regions, stages = Counter(), Counter()
    for key, value in values.items():
        if isinstance(key, tuple):
            key, stage = key
            stages[stage] += value
        regions[key] += value
    return regions, stages


class Regions:
    """Integrate the same positions in independent counter and timing boots."""

    def __init__(self, expected, entries, plain, sampled, *, sliding_sites=None):
        from spec_regions import plan
        schedule, self.payload = plan(expected[1], entries)
        self.schedule = [list(transitions(shape, groups))
                         for (shape, _, _), groups in zip(expected[1], schedule, strict=True)]
        if sliding_sites is not None:
            for groups in self.schedule:
                actual = [a//2 for key, a, _ in groups if key == ("Five sliding", "Output")]
                if actual != list(sliding_sites):
                    raise ValueError("profiled sliding sites differ from the measured graph")
        if len(plain) != 4 or len(sampled) != 4:
            raise ValueError("need a pair of TP4 worlds")
        self.pairs = {id(s): p for s, p in zip(sampled, plain)}
        self.rows = defaultdict(dict)

    def collect(self, b, counters, convert, steps, lo, n):
        from spec_regions import partition
        if lo != b*n or len(self.schedule) != n or id(steps) in self.rows[b]:
            raise ValueError("different positions or duplicate rank")
        free = self.pairs[id(steps)]
        if any(free[i][0] != steps[i][0] or steps[i][0][1] != ARMS[b] for i in range(lo, lo+n)):
            raise ValueError("different shapes, arms or cursor paths")
        rows = {offset+i: rank[lo+i][1] for offset, rank in ((0, free), (n, steps)) for i in range(n)}
        self.rows[b][id(steps)] = partition(self.schedule, rows, counters, convert)

    def report(self, names, misses):
        if (self.rows.keys() != set(range(2, len(ARMS))) or self.rows.keys() != misses.keys()
                or any(set(r) != self.pairs.keys() for r in self.rows.values())):
            raise ValueError("incomplete whole-step profiling")
        print("Per GPU, ms/step, sampled ms/step, L2 read misses MB, gap to 234 GB/s in ms"
              " at 0/-5/+5 us, matrix MB")
        for arm, name in enumerate(names):
            bursts = [b for b in self.rows if ARMS[b] == arm]
            sums = [Counter() for _ in range(5)]
            for b in bursts:
                for data in self.rows[b].values():
                    for acc, values in zip(sums, data, strict=True):
                        acc.update(values)
            count = len(self.schedule)*4*len(bursts)
            if not isclose(sum(sums[2].values()) / count, mean(misses[b][0] for b in bursts),
                           rel_tol=1e-10):
                raise ValueError("lost counter traffic at a region boundary")
            regions, stages = zip(*(regroup(row) for row in sums))
            for key in (*regions[0], "Total"):
                def amount(row):
                    return sum(row.values()) if key == "Total" else row[key]
                plain, sampled, *mb = (amount(r)/count/1e6 for r in regions)
                values = (plain, sampled, mb[0], *(plain-x/234 for x in mb),
                          amount(self.payload)/len(self.schedule)/1e6)
                print("Region", name, key, *(f"{x:.4f}" for x in values))
            for key in ("Output", "Extra", "Low", "Attention", "Reduction", "Input", "Between"):
                plain, sampled, *mb = ((sum(r.values()) if key == "Between" else r[key])/count/1e6
                                       for r in stages)
                values = (plain, sampled, mb[0], *(plain-x/234 for x in mb))
                print("Transition", name, key, *(f"{x:.4f}" for x in values))
            # Report each type separately without assigning a reader's
            # traffic to its eventual consumer.
            for region in ("Five sliding", "Five indexed", "Seven exchanges"):
                keys = [key for key in sums[0] if isinstance(key, tuple) and key[0] == region]
                sites = {sum(key == (region, "Output") for key, _, _ in groups)
                         for groups in self.schedule}
                if len(sites) != 1 or any(sum(row[k] for k in keys) != total[region]
                                         for row, total in zip(sums[:2], regions[:2])):
                    raise ValueError("transition group changed or lost time")
                for key in keys:
                    plain, sampled, *mb = (row[key]/count/1e6 for row in sums)
                    values = (plain, sampled, mb[0], *(plain-x/234 for x in mb))
                    print("TransitionGroup", name, region, next(iter(sites)), key[1],
                          *(f"{x:.4f}" for x in values))
            # Keep the 28 sliding residuals comparable across trials.
            for label, parts in (("Low", ("Low",)), ("Input", ("Input",)),
                                 ("Combined", ("Low", "Input"))):
                plain, sampled, *mb = (sum(row["Five sliding", k] for k in parts) / count / 1e6
                                       for row in sums)
                values = (plain, sampled, mb[0], *(plain-x/234 for x in mb))
                print("SlidingResidual", name, label, *(f"{x:.4f}" for x in values))


class Event(NamedTuple):
    step: int
    node: int
    label: str
    local: Difference
    margin: int


def matched_cost(positions, candidates, ranks, n):
    """Use the four-rank mean duration on the same arm, cursor and exchange.

    Only the flagged pair (previous exit to this exit) contributes to
    the per-step estimate. The neighboring pairs are separate checks
    for a displaced cost. Never sum overlapping three-pair windows.
    """
    selected = {(v.step, v.node) for v in candidates}
    for event in candidates:
        if event.margin <= 0:
            continue
        i, m = event.step, event.node
        group = positions[i % n]
        if len(group) != 4 or i not in group:
            raise ValueError("unpaired speculative position")
        controls = [j for j in group if (j, m) not in selected]
        if not controls:
            continue

        def window(j, k):
            clocks = [r[j][1] for r in ranks]
            return mean(t[2*k+2] - t[2*k] for t in clocks)

        def delta(k):
            return window(i, k) - mean(window(j, k) for j in controls)

        isolated = (0 < m < TARGET-1 and
                    all((j, k) not in selected for j in group for k in (m-1, m+1)))
        neighbors = (delta(m-1), delta(m+1)) if isolated else None
        yield event, delta(m), neighbors


def arrival_order(ranks, n, events, matched):
    """Keep reply order intact so an episode spanning several arms stays visible."""
    confirmed, extra = defaultdict(Counter), Counter()
    for event in events:
        if event.margin > 0:
            confirmed[event.step//n][event.local.rank] += 1
    for event, delta, _ in matched:
        extra[event.step//n] += delta
    for b in range(2, len(ARMS)):
        clocks = [rank[i][1] for rank in ranks for i in range(b*n, (b+1)*n)]
        whole = mean(t[-1]-t[0] for t in clocks)
        exchanges = mean(sum(t[2:2*TARGET+1:2])-sum(t[1:2*TARGET:2]) for t in clocks)
        counts = confirmed[b]
        yield (b, *(counts[r] for r in range(4)), whole/1e6, exchanges/1e6, extra[b]/n/1e6)


def arrivals(names, expected, ranks, n, threshold=25000):
    """Bound the selected rank's delay behind its latest peer using nearby target exchanges.

    Local duration first selects a possible straggler. No raw timestamps
    from separate GPUs are compared without the neighboring constraints.
    Keep all actual graph positions including both endpoints of the reply.
    """
    if len(ranks) != 4 or len(expected[1]) != n:
        raise ValueError("different number of ranks or positions")
    groups = [intervals(*shape)[1:2*TARGET:2] for shape, _, _ in expected[1]]
    positions, hits = defaultdict(lambda: defaultdict(list)), defaultdict(list)
    for i in range(2*n, len(ARMS)*n):
        arm = ranks[0][i][0][1]
        positions[arm][i % n].append(i)
        clocks = [r[i][1][:2*TARGET+1] for r in ranks]
        for m, label in enumerate(groups[i % n]):
            local = difference([t[2*m:2*m+3] for t in clocks])
            if local.lead < threshold:
                continue
            limits = [bounds(clocks, m, local.rank, radius, slack_ns=1000) for radius in (4, 8)]
            floor = min(v.margin.low for v in limits)
            hits[arm].append(Event(i, m, label, local, floor))
    print("Target exchange cases with shortest duration ahead by at least", threshold/1000,
          "us. Count, proven latest at both radii, rank counts, excess preceding,"
          " shorter inside and combined difference us. Counts per schedule.")
    print("Matched against same-position sweeps below the selection threshold."
          " Count, mean us, total ms/step. Isolated count and previous, selected,"
          " following pair differences in us.")
    ordered = []
    for a, name in enumerate(names):
        if len(positions[a]) != n or any(len(group) != 4 for group in positions[a].values()):
            raise ValueError("unbalanced step count")
        sample = hits[a]
        matched = list(matched_cost(positions[a], sample, ranks, n))
        ordered.extend(matched)
        labels = sorted({e.label for e in sample})
        for kind in ("All", *labels):
            rows = [e for e in sample if kind in ("All", e.label)]
            late = [e.local for e in rows if e.margin > 0]
            counts = Counter(d.rank for d in late)
            fields = [mean(getattr(d, k) for d in late)/1000
                      for k in ("preceding", "exchange", "combined")] if late else []
            print("Arrival", name, kind, len(rows), len(late), *(counts[r] for r in range(4)),
                  *(f"{v:.2f}" for v in fields))
            cases = [(d, sides) for event, d, sides in matched if kind in ("All", event.label)]
            if cases:
                costs = [d for d, _ in cases]
                isolated = [(s[0], d, s[1]) for d, s in cases if s is not None]
                print("Matched", name, kind, len(cases), f"{mean(costs)/1000:.2f}",
                      f"{sum(costs)/(4*n*1e6):.5f}", len(isolated),
                      *(f"{mean(group)/1000:.2f}" for group in zip(*isolated)))
    print("ArrivalOrder physical reply (from zero), confirmed late counts per rank, mean ms/step"
          " for graph, target exchanges and matched excess. Rotations mix arms within a reply.")
    events = [event for group in hits.values() for event in group]
    for b, *values in arrival_order(ranks, n, events, ordered):
        print("ArrivalOrder", b, *values[:4], *(f"{x:.5f}" for x in values[4:]))
