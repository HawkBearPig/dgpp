"""When do the actual expert choices become usable relative to input delivery?"""

from collections import Counter, defaultdict
from statistics import mean
from typing import NamedTuple

from spec_regions import regions
from spec_report import intervals


class Fork(NamedTuple):
    region: str
    mixer: int
    scores: int
    selection: int
    table: int
    reader: int
    gather: int


def route_plan(graph, bus, shape):
    """Walk from each ordinary target gather through both real expert dependencies."""
    children = defaultdict(list)
    for node, (_, _, parents) in graph.items():
        for parent in parents:
            children[parent].append(node)

    def only(nodes, kind):
        match, = (k for k in nodes if kind in graph[k][1])
        return match

    names = intervals(*shape)
    parts = list(regions(names))
    plan = []
    for idx, (key, start, _) in enumerate(parts):
        if key != "Experts":
            continue
        if names[start-1] != "InGather":
            raise ValueError("missing input gather")
        gather = bus[start//2-1]
        unpack = only(children[gather], "unpack_kernel")
        expert = only(children[unpack], "early_short_expert")
        table = only(graph[expert][2], "route_tables_kernel")
        reader = only(children[table], "prefetch_routed_pair")
        selection = only(graph[table][2], "router_select_16_kernel")
        scores = only(graph[selection][2], "grouped_router_dots_kernel")
        mixer = only(graph[scores][2], "hc_decode_expand_collapse")
        product = only(graph[gather][2], "packed_narrow_kernel")
        if mixer not in graph[product][2]:
            raise ValueError("routing and input have different producers")
        plan.append(Fork(parts[idx-1][0], mixer, scores, selection, table, reader, gather))
    if (Counter(p.region for p in plan) != Counter({"Opening": 1, "Five sliding": 28,
                                                  "Five indexed": 9, "Seven exchanges": 3})
            or len({p.reader for p in plan}) != 41):
        raise ValueError("incomplete routing coverage")
    return plan


def windows(plan, times):
    """All differences use a single GPU clock. Clip at the gather grid's end."""
    previous = 0
    for p in plan:
        end = times[p.gather][1]
        ready = [times[k][1] for k in (p.mixer, p.scores, p.selection, p.table)]
        if previous > ready[0] or any(b < a for a, b in zip(ready, ready[1:])):
            raise ValueError("overlapping windows or unordered routing completions")
        previous = end
        start, finish = times[p.reader]
        before = max(0, min(start, end) - ready[-1])
        overlap = max(0, min(finish, end) - max(ready[-1], start))
        spans = [max(0, end-t) for t in ready]
        if before + overlap > spans[-1]:
            raise ValueError("reader outside opportunity window")
        yield p.region, (*spans, before, overlap, int(ready[-1] >= end))


class Routes:
    def __init__(self):
        self.data = defaultdict(list)

    def collect(self, arm, plan, times):
        self.data[arm].extend(windows(plan, times))

    def report(self, names, steps):
        print("Route windows to input gather grid end. Total ms per step per GPU from"
              " mixer, scores, selection, tables. Then table to reader start, reader"
              " overlap, percent with no table lead. Opening excluded from Between.")
        for arm, name in enumerate(names):
            items = self.data[arm]
            if len(items) != 4*steps*41:
                raise ValueError("expected one complete rotation and four GPUs")
            for key in ("Opening", "Five sliding", "Five indexed", "Seven exchanges", "Between"):
                rows = [values for region, values in items if
                        (region != "Opening" if key == "Between" else region == key)]
                *spans, late = zip(*rows)
                print("Window", name, key, len(rows),
                      *(f"{sum(v)/(4*steps*1e6):.5f}" for v in spans), f"{100*mean(late):.2f}")
