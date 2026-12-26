#!/usr/bin/env python3
"""Fluid feasibility of reading the principal HY4.1 matrices ahead of use.

Join an address replay to the *unprofiled* member of a matched pulse boot.
One ideal read producer per GPU, one perfect finite FIFO. Bytes in that FIFO
are for future products in consumption order. Transfer and consumption have
no granularity, software/SM cost, contention, or extra storage traffic. The
ordinary release rule exposes each expert list only in its own work interval.
The offline oracle knows all lists at the start of the graph. Both start cold.
"""

import argparse
from collections import Counter
from math import inf, isclose, isfinite
from pathlib import Path
from statistics import mean
from typing import NamedTuple

import spec_counters
import spec_stream
from spec_report import intervals, phases, same_scalar_work

MIB = 1 << 20
CAPACITIES = (0, 1, 4, 8, 12, 18, 24, 48, inf)


class Window(NamedTuple):
    name: str
    ns: int
    fixed: int
    routed: int


def timeline(fixed, dynamic, ticks, names):
    """Work j runs from completion j to entry j+1, including both edge bins."""
    n = len(fixed)
    if (not n or len(dynamic) != n or len(ticks) != 2*n or len(names) != 2*n-1 or
            min(fixed) < 0 or min(dynamic) < 0 or ticks[-1] <= ticks[0]):
        raise ValueError("bad demand or timing geometry")
    out = []
    for i, (a, b) in enumerate(zip(ticks, ticks[1:])):
        if b < a:
            raise ValueError("overlapping time windows")
        f, d = (0, 0) if i % 2 else (fixed[i//2], dynamic[i//2])
        out.append(Window(names[i], b-a, f, d))
    return tuple(out)


class Flow(NamedTuple):
    # All fields except 'ns' are bytes, including lost service opportunities.
    ns: float
    payload: int
    floor: float
    exposed: float
    blocked: float
    exhausted: float
    prefetched: float
    peak: float


def simulate(steps, rate, capacity, work, exchange, *, oracle=False, details=None):
    """Evaluate each rank/step independently. No service carries across a step.

    Every interval has a time floor scaled from the paired release. At a
    product, consume already staged bytes first and read the rest at rate.
    A read that extends past the floor is exposed. Any spare read service
    can fill the FIFO. Attribute unused service first to the lack of known
    future demand, then to the store limit on bytes still eligible.
    """
    if (not steps or not isfinite(rate) or rate <= 0 or not capacity >= 0 or
            not 0 <= work <= 1 or not 0 <= exchange <= 1):
        raise ValueError("invalid rate, store or timing fraction")
    scales = work*rate, exchange*rate
    payload = 0
    peak = floor = exposed = blocked = exhausted = prefetched = elapsed = 0.
    check_oracle = oracle and capacity == inf
    for windows in steps:
        # Remaining includes staged bytes. The unbounded offline schedule
        # also has a closed recurrence: at each boundary enough time must
        # have passed for cumulative bytes and all inherited time floors.
        remaining = sum(w.fixed+w.routed if oracle else w.fixed for w in windows)
        inventory = clock = bound = 0.
        demand = 0
        for i, (name, ns, fixed, routed) in enumerate(windows):
            budget = scales[i % 2]*ns
            known = fixed+routed if oracle else fixed
            remaining -= known
            hit = min(inventory, known)
            inventory -= hit
            due = fixed+routed-hit
            demand += fixed+routed
            if check_oracle:
                bound = max(bound+budget, demand)
            floor += budget
            if due > budget:
                clock += due
                exposed += due-budget
                if details is not None:
                    details["exposed"][name] += due-budget
            else:
                clock += budget
                spare = budget-due
                eligible = min(spare, max(0., remaining-inventory))
                admitted = min(eligible, max(0., capacity-inventory))
                inventory += admitted
                prefetched += admitted
                peak = max(peak, inventory)
                blocked += eligible-admitted
                exhausted += spare-eligible
                if details is not None:
                    details["blocked"][name] += eligible-admitted
                    details["exhausted"][name] += spare-eligible
            if inventory > remaining+.001:
                raise ValueError("prefetched beyond this graph's known payload")
        if remaining or inventory > .001 or peak > capacity+.001:
            raise ValueError("inventory violation at graph end")
        if check_oracle and not isclose(clock, bound, abs_tol=.001):
            raise ValueError("offline cumulative-demand check failed")
        payload += demand
        elapsed += clock
    if (not isclose(elapsed, floor+exposed, abs_tol=.001) or
            not isclose(elapsed, payload+blocked+exhausted, abs_tol=.001) or
            prefetched > payload+.001):
        raise ValueError("producer service or demand was not conserved")
    return Flow(elapsed/rate, payload, floor, exposed, blocked, exhausted, prefetched, peak)


def load(root, reference, paired):
    (burst, path), entries, trials = spec_stream.load(root, reference)
    ref, = phases(reference / "free1.json")
    signature, ranks = spec_counters.unprofiled(paired, ref)
    n = len(entries)
    if (not same_scalar_work((burst, path), signature) or len(ranks) != 4 or
            len(trials) != n or len(path) != n or not n):
        raise ValueError("unmatched TP4 workload, cursors or adaptive shapes")
    demands = []
    for entry, (shape, _, _) in zip(entries, path):
        fixed, routed = spec_stream.amounts(entry)
        names = intervals(*shape)
        if (shape[0] != 1 or entry[0][0] != shape[1] or len(fixed) != 240 or
                len(names) != 479 or len(routed) != 240 or
                any(bool(d) != (names[2*j] == "Experts") for j, d in enumerate(routed))):
            raise ValueError("unexpected scalar demand or expert release bin")
        demands.append((fixed, routed, names))
    steps = []
    gaps = 0
    for rank in ranks:
        # The first and last bursts condition the scheduler and profile PM.
        # Only the middle burst supplies elapsed times. Never subtract clocks
        # across devices or average timestamps before applying max().
        elapsed = 0
        for k, (fixed, routed, names) in enumerate(demands):
            ticks = rank[n+k][1]
            windows = timeline(fixed, routed, ticks, names)
            steps.append(windows)
            elapsed += sum(w.ns for w in windows)
            if k:
                gap = ticks[0]-rank[n+k-1][1][-1]
                if gap < 0:
                    raise ValueError("overlapping graphs")
                gaps += gap
                elapsed += gap
        if elapsed != rank[2*n-1][1][-1]-rank[n][1][0]:
            raise ValueError("miscounted full decode time")
    return steps, gaps/len(steps), mean(row[0] for row in trials)


def sweep(steps, rate, work, exchange):
    """At each store size compare the two release rules at identical floors."""
    results = {}
    prior = (inf, inf)
    for size in CAPACITIES:
        late, oracle = (simulate(steps, rate, size*MIB, work, exchange, oracle=mode)
                        for mode in (False, True))
        if (late.ns > prior[0]+.001 or oracle.ns > prior[1]+.001 or
                late.ns+.001 < oracle.ns or (not size and not isclose(late.ns, oracle.ns))):
            raise ValueError("adding capacity or earlier releases increased elapsed time")
        results[size] = late, oracle
        prior = late.ns, oracle.ns
    return results


def describe(steps, gaps, flat, rate):
    n = len(steps)
    work_ns = sum(w.ns for s in steps for w in s[::2])/n
    exchange_ns = sum(w.ns for s in steps for w in s[1::2])/n
    payload = sum(w.fixed+w.routed for s in steps for w in s)/n
    dynamic = sum(w.routed for s in steps for w in s)/n
    if not isfinite(rate) or rate <= 0:
        raise ValueError("need a positive stream rate")
    ideal = payload/rate
    measured = work_ns+exchange_ns
    print(f"{n//4} matched steps x 4 GPUs. Arithmetic means per GPU per graph.")
    print(f"Principal demand {payload/1e9:.6f} GB ({(payload-dynamic)/1e9:.6f} fixed,",
          f"{dynamic/1e9:.6f} routed). {rate:g} GB/s gives {ideal/1e6:.5f} ms.")
    print(f"Observed graph {measured/1e6:.5f} ms ({work_ns/1e6:.5f} work,",
          f"{exchange_ns/1e6:.5f} exchanges), {payload/measured:.2f} useful GB/s.",
          f"Inter-graph gaps {gaps/1e6:.5f} ms/step excluded from model.")
    print(f"With observed gaps {(measured+gaps)/1e6:.5f} ms/step,",
          f"{payload/(measured+gaps):.2f} GB/s. Measured flat read walk",
          f"{flat/1e6:.5f} ms, {payload/flat:.2f} GB/s.")
    print("Model assumes a perfect FIFO and a continuous independent producer, cold each graph.",
          "No extra cost for cache, issue, computation or rank synchronization beyond the floors.")
    print("W and X retain fractions of observed work and collective intervals as elapsed floors.",
          "Both intervals already overlap reads. Scaling is a sensitivity test.")
    print("Excess ms/step above payload divided by rate. Late routes are first known in Experts.",
          "The Oracle has every address at graph entry and unlimited storage within each graph.")
    print("Late-route columns give FIFO size in MiB, followed by unlimited storage and the Oracle.")
    print(" W%  X%", *(f"{str(v) if v != inf else 'Unlimited':>9}" for v in CAPACITIES),
          f"{'Oracle':>9}")
    summaries = []
    scale = n*1e6
    for work in (1., .9, .8, 0.):
        for wait in (1., .5, 0.):
            results = sweep(steps, rate, work, wait)
            cells = [v[0] for v in results.values()] + [results[inf][1]]
            print(f"{work*100:3.0f} {wait*100:3.0f}",
                  *(f"{r.ns/scale-ideal/1e6:9.4f}" for r in cells))
            late, oracle = results[18]
            summaries.append((work, wait, late, oracle, results[inf][0]))
    print("18 MiB store, late routes. Read time beyond floors is Exposed. Unused service",
          "splits into Full (store limit) and NoFuture (no additional known work).")
    print("Route is time saved by offline expert addresses at 18 MiB. Store is time saved",
          "by removing the store limit with late routes. These savings overlap.")
    print(" W%  X%   Step_ms   GB/s   Exposed    Full  NoFuture  Route   Store  FIFO_MB/step Peak_MiB")
    for work, wait, late, oracle, unlimited in summaries:
        print(f"{work*100:3.0f} {wait*100:3.0f} {late.ns/scale:9.4f} {late.payload/late.ns:6.1f}",
              *(f"{v/rate/scale:8.4f}" for v in (late.exposed, late.blocked, late.exhausted)),
              f"{(late.ns-oracle.ns)/scale:7.4f} {(late.ns-unlimited.ns)/scale:7.4f}",
              f"{late.prefetched/scale:11.3f} {late.peak/MIB:8.2f}")
    print("Largest 18 MiB late-route contributions in ms/step with observed exchange floors.")
    for work in (1., .9, .8, 0.):
        details = {key: Counter() for key in ("exposed", "blocked", "exhausted")}
        simulate(steps, rate, 18*MIB, work, 1., details=details)
        for key, groups in details.items():
            print(f"W={work:.0%} {key:9}",
                  *(f"{name} {v/rate/scale:.4f}" for name, v in groups.most_common(5) if v > .001))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--paired", required=True, type=Path)
    parser.add_argument("--stream-gbps", required=True, type=float)
    args = parser.parse_args()
    describe(*load(args.root, args.reference, args.paired), args.stream_gbps)


if __name__ == "__main__":
    main()
