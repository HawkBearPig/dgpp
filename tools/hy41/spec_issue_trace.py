#!/usr/bin/env python3
"""Locate overlap and downstream costs in Hy4.1 graph interventions."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import NamedTuple

from kernel_report import records
from spec_delivery import RESIDUAL
from spec_fold import (DIRECT, DRAIN, FEED, INDEXED, INDEXED_SITES, OPENING, OPENING_STUDIES, ORACLES,
                       PAIR_STUDIES, PREPARED, PROJECTION_STUDIES, ROUTER_STUDIES, SHARING,
                       SPLIT, SUPPLEMENT)
from spec_interval import ISSUE_QUERY, SLIDING, identity, live, schedule
from spec_issue import STAGES, clock_fit, layout, spans
import spec_oracle
from spec_stream import load


def additions(lines, rank, steps, n, residual):
    """Only the two conditioning replies may have extra recording kernels."""
    by_graph = defaultdict(set)
    selected = set()
    for line in lines:
        if not line.startswith("ISSUE_SEED "):
            continue
        r, g, m, action, node = map(int, line.split()[1:])
        key = (r, g, m, action)
        if key in selected or node in by_graph[g]:
            raise ValueError("duplicate recording node")
        selected.add(key)
        by_graph[g].add(node)
    expected = {(rank, g, m+j, action) for g in range(4) for m in SLIDING
                for j in (1, 3) for action in (0, 1)} if residual else set()
    if selected != expected:
        raise ValueError("unexpected recording nodes")
    return {i: by_graph[meta[0]] if i < 2*n else set() for i, (meta, _) in steps.items()}


def auxiliary_readers(lines, rank, steps, extras, enabled):
    """Associate the additional branch with its exact cloned graph, arm and site."""
    expected = set()
    nodes = {}
    for line in lines:
        if enabled and line.startswith("ISSUE_AUX "):
            r, g, m, arm, _, placement, _ = map(int, line.split()[1:])
            if placement:
                expected.add((r, g, m, arm))
        elif line.startswith("ISSUE_AUX_NODE "):
            r, g, m, arm, node = map(int, line.split()[1:])
            key = (r, g, m, arm)
            if r != rank or key in nodes or node <= 0:
                raise ValueError("invalid supplemental node")
            nodes[key] = node
    if set(nodes) != expected or len(set(nodes.values())) != len(nodes):
        raise ValueError("different supplemental node inventory")
    by_graph = defaultdict(dict)
    for (_, g, m, arm), node in nodes.items():
        by_graph[g, arm][m] = node
    for i, ((g, arm, _, _), _) in steps.items():
        extras[i] = extras[i].union(by_graph[g, arm].values())
    return by_graph


def residual_times(m, ts, times, offset, pairs, j):
    # Relative to the actual transfer, how soon did the residual update
    # finish and how much of that lead survived both successor exchanges?
    _, hc, product = pairs["Input" if j == 3 else "Low"]
    start, end = times[hc]
    first, last = times[product]
    k = 2*(m+j)
    a, b = ts[k+1]+offset, ts[k+2]+offset
    return (b-a, start-a, end-b, 100*(end < b),
            first-b, last-b, ts[k+3]-ts[k], ts[2*(m+5)+1]-ts[k])


def split_times(times, pairs, router):
    """Measure both successors entirely in the CUPTI clock domain."""
    readers, residual, projection = pairs["Input"]
    ready = times[residual][1]
    end_read = max(times[r][1] for r in readers)
    start, end = times[projection]
    output_end = times[pairs["Output"][2]][1]
    advance = min(times[r][0] for r in readers)-output_end
    return ((end_read-ready)/1000, 100*(end_read > ready), (start-ready)/1000,
            (end-ready)/1000, (times[router][1]-ready)/1000, advance/1000)


def opening_leads(times, pairs):
    """Measure the chain relative to its two native parents and its consumers."""
    (_, previous), _, hybrid = pairs["Hybrid"]
    (q, kv), hc, low = pairs["Low"]
    (reader,), _, gate = pairs["Gate"]
    first = times[q][0]
    early = times[hybrid][1]-first
    return (max(0, times[hybrid][1]-times[previous][1])/1000,
            early/1000, 100*(early > 0),
            (times[kv][1]-times[hc][1])/1000, 100*(times[kv][1] > times[hc][1]),
            (times[low][1]-times[hc][1])/1000,
            (times[gate][0]-times[reader][0])/1000,
            (times[gate][1]-times[reader][1])/1000, 100*(times[reader][1] > times[gate][1]),
            (times[gate][1]-times[gate][0])/1000)


def opening_grid_times(times, pairs):
    """Split the gate lead into earlier issue and later consumption on the same GPU clock."""
    _, producer, product = pairs["Hybrid"]
    (reader,), _, gate = pairs["Gate"]
    origin, delivered = times[producer]
    start, done = times[product]
    return ((done-start)/1000, (done-delivered)/1000,
            (times[reader][0]-origin)/1000, (times[gate][0]-origin)/1000)


def drain_grid_times(graph, times, pairs):
    """Locate the first two reads relative to the producer and both joins."""
    (first, second), latent, hybrid = pairs["Hybrid"]
    (query, kv), _, _ = pairs["Low"]
    (gate,), _, product = pairs["Gate"]
    accum, = (n for n in graph[first][2] if "accum_ordered" in graph[n][1])
    down, = graph[accum][2]
    prior, = (n for n in graph[first][2] if n != accum)
    if ("finish_short_expert" not in graph[down][1] or accum not in graph[latent][2]
            or set(graph[query][2]) != {hybrid, second}):
        raise ValueError("unrecognized expert handoff")
    start, end = times[down]
    return ((end-start)/1000, *((t-end)/1000 for t in (
        times[prior][1], times[accum][1], times[latent][0], times[first][0], times[query][0],
        times[second][1], times[kv][1], times[gate][0], times[hybrid][1], times[product][1])),
        100*(max(times[first][0], times[query][0]) < end))


def opening_paths(graph, bus, shape):
    """Identify the native output and optional Q_A readers before graph cloning."""
    from spec_regions import regions
    from spec_report import intervals
    children = defaultdict(list)
    for node, (_, _, parents) in graph.items():
        for parent in parents:
            children[parent].append(node)

    def readers(parent):
        return [n for n in children[parent] if "l2_prefetch_kernel" in graph[n][1]]

    paths = defaultdict(list)
    expected = {"Five sliding": 28, "Five indexed": 9, "Seven exchanges": 3}
    for group, start, _ in regions(intervals(*shape)):
        if group not in expected:
            continue
        m = start // 2
        accum, = (n for n in graph[bus[m]][2] if "accum_ordered_vec" in graph[n][1])
        down, = graph[accum][2]
        first, = readers(accum)
        second, = readers(first)
        product, = (n for n in graph[bus[m+1]][2] if "hybrid_packed_narrow" in graph[n][1])
        query = readers(product)
        if ("finish_short_expert" not in graph[down][1] or bus[m] not in graph[product][2]
                or len(query) != int(group != "Seven exchanges")
                or (query and set(graph[query[0]][2]) != {product, second})
                or (m in SLIDING) != (group == "Five sliding")):
            raise ValueError("unexpected native opening dependencies")
        paths[group].append((down, accum, first, product, bus[m+1], *query))
    if {key: len(nodes) for key, nodes in paths.items()} != expected:
        raise ValueError("incomplete opening inventory")
    return paths


def opening_times(times, path):
    """Use actual clone activity, including starts before the producer exits."""
    down, accum, first, product, gather, *query = path
    end = times[down][1]
    points = times[accum][1], times[first][0], times[product][1], times[gather][1]
    result = (*((t-end)/1000 for t in points), 100*(times[first][0] < end))
    if not query:
        return result
    start = times[query[0]][0]
    return (*result, (start-end)/1000, 100*(start < end), 100*(start < times[product][1]))


class IndexedPath(NamedTuple):
    down: int
    accum: int
    first: int
    second: int
    product: int
    gather: int
    query_read: int
    kv_read: int
    key_read: int
    gate_read: int
    mixer: int
    low: int
    gate: int
    low_gather: int
    high_read: int
    norm: int
    high: int


def indexed_paths(graph, bus, openings):
    """Follow both sets of readers through the indexed key and attention gate."""
    children = defaultdict(list)
    for node, (_, _, parents) in graph.items():
        for parent in parents:
            children[parent].append(node)

    def successor(parent, name):
        node, = (n for n in children[parent] if name in graph[n][1])
        return node

    result = []
    for m, path in zip(INDEXED_SITES, openings["Five indexed"], strict=True):
        down, accum, first, product, gather, q = path
        if gather != bus[m+1]:
            raise ValueError("wrong indexed opening")
        second = successor(first, "l2_prefetch_kernel")
        kv = successor(q, "l2_prefetch_kernel")
        key = successor(kv, "l2_prefetch_kernel")
        read = successor(key, "l2_prefetch_kernel")
        mixer = successor(gather, "hc_decode_expand_collapse")
        low = successor(mixer, "packed_narrow_kernel")
        gate = successor(low, "packed_narrow_kernel")
        if (low not in graph[bus[m+2]][2] or any(graph[n][2] != (p,) for n, p in
                ((second, first), (kv, q), (key, kv), (read, key)))):
            raise ValueError("changed indexed key or gate chain")
        high_read = successor(low, "l2_prefetch_kernel")
        unpack = successor(bus[m+2], "unpack_low")
        norm = successor(unpack, "norm_append_kernel")
        high = successor(norm, "packed_narrow_kernel")
        result.append(IndexedPath(down, accum, first, second, product, gather, q, kv, key, read,
                                  mixer, low, gate, bus[m+2], high_read, norm, high))
    return result


def indexed_grid_times(times, p):
    """Track competition in the previous expert and the lead surviving to each consumer."""
    start, end = times[p.down]
    q = times[p.query_read][0]
    points = (end, times[p.accum][1], times[p.first][0], times[p.second][1], times[p.product][1],
              times[p.gather][1], q, times[p.kv_read][1], times[p.key_read][1], *times[p.gate_read],
              times[p.mixer][1], times[p.low][1], *times[p.gate])
    return (*((t-start)/1000 for t in points), 100*(times[p.first][0] < end),
            100*(q < end), 100*(q < times[p.product][1]),
            100*(times[p.key_read][1] < times[p.low][0]), 100*(times[p.gate_read][1] < times[p.gate][0]))


def indexed_gather_times(times, p):
    """Determine how a shorter low gather changes downstream completion on the same GPU."""
    origin = times[p.down][0]
    start, end = times[p.low_gather]
    points = (times[p.low][0], start, end, times[p.norm][1], *times[p.high_read], *times[p.high])

    def overlap(n):
        a, b = times[n]
        return max(0, min(b, end)-max(a, start))/1000

    return (*((t-origin)/1000 for t in points), (end-start)/1000,
            overlap(p.gate_read), overlap(p.gate), overlap(p.high_read), 100*(times[p.gate_read][1] <= start))


def router_path(graph, router):
    """Follow the selection branch without relying on stream or node order."""
    def child(parent, label):
        node, = (k for k, (_, name, deps) in graph.items() if parent in deps and label in name)
        return node

    select = child(router, "router_select_16_kernel")
    table = child(select, "route_tables_kernel")
    return (router, select, table, child(table, "prefetch_routed_pair"),
            child(table, "early_short_expert"))


def router_grid_times(times, path, pairs, gather):
    """Keep the producer, competing projection, and first expert reads on one clock."""
    router, select, table, reader, gate = path
    _, mixer, product = pairs["Input"]
    origin, ready = times[mixer]
    start, end = times[router]
    delivered = times[gather][1]
    return ((ready-origin)/1000, (start-ready)/1000, 100*(start < ready),
            (end-start)/1000, (end-ready)/1000, (times[select][1]-ready)/1000,
            (times[table][1]-ready)/1000, (times[product][1]-ready)/1000,
            (delivered-ready)/1000, (times[reader][0]-delivered)/1000,
            (times[reader][1]-delivered)/1000, (times[gate][0]-delivered)/1000,
            (times[gate][1]-delivered)/1000)


def next_expert_path(graph, route, gather, latent):
    """Verify both joins before attributing the next expert's elapsed time."""
    _, _, table, reader, gate = route
    unpack, = (n for n in graph[gate][2] if "unpack_kernel" in graph[n][1])
    accum, = (n for n in graph[latent][2] if "accum_ordered_vec" in graph[n][1])
    down, = graph[accum][2]
    if (graph[unpack][2] != (gather,) or set(graph[gate][2]) != {unpack, table}
            or "finish_short_expert" not in graph[down][1] or set(graph[down][2]) != {gate, reader}):
        raise ValueError("different expert dependencies")
    return gather, unpack, table, reader, gate, down, accum, latent


def next_expert_times(times, path):
    """Disjoint costs from gather grid exit through the next latent grid entry."""
    gather, unpack, table, reader, gate, down, accum, latent = path
    t = times[gather][1]
    u, r = times[unpack][1], times[table][1]
    g0, g1 = times[gate]
    d0, d1 = times[down]
    end = times[latent][0]
    cuts = t, max(r, u), g0, g1, d0, d1, times[accum][1], end
    # PDL allows negative gaps. Do not count overlap twice or clip it.
    return ((u-t)/1000, (r-t)/1000, 100*(r > u), (g0-times[reader][0])/1000,
            *((b-a)/1000 for a, b in zip(cuts, cuts[1:])), (end-t)/1000)


def from_delivery(times, origin, pairs, route, expert):
    """Use a fixed exchange boundary so extra lead cannot hide a later consumer."""
    router, select, table, reader, gate = route
    gather, _, _, _, _, down, _, latent = expert
    _, mixer, product = pairs["Input"]
    points = (times[mixer][1], times[product][1], *times[router], times[select][1],
              times[table][1], *times[reader], times[gather][1], *times[gate],
              times[down][1], times[latent][0])
    return tuple((v-origin)/1000 for v in points)


def value_times(times, delivery, pairs, expert):
    """Anchor before both router read placements, even if the reduction shifts."""
    _, value, output = pairs["Output"]
    _, _, _, reader, gate, _, _, latent = expert
    origin = times[value][1]
    points = (times[output][1], delivery, times[reader][0], *times[gate], times[latent][0])
    return tuple((v-origin)/1000 for v in points)


def siblings(graph, times, pairs, router):
    """Time both branches released by this mixer and the other router parent."""
    _, mixer, product = pairs["Input"]
    parents = graph[router][2]
    if len(parents) != 2 or mixer not in parents or graph[product][2] != (mixer,):
        raise ValueError("unexpected input fork")
    other, = (node for node in parents if node != mixer)
    if other != pairs["Gate"][2]:
        raise ValueError("unexpected second router parent")
    ready = times[mixer][1]
    start, end = times[product]
    begin, finish = times[router]
    overlap = max(0, min(finish, end)-max(begin, start))
    return ((times[other][1]-ready)/1000, (start-ready)/1000, (end-start)/1000,
            (begin-start)/1000, 100*(begin < start), overlap/1000)


def query_times(m, ts, times, offset, pairs):
    (reader,), norm, product = pairs["Query"]
    start, end = times[reader]
    low = pairs["Low"][2]
    gate = pairs["Gate"][2]
    # The blank reader retains the grid and wait for the control.
    return (start-times[low][1], end-start, end-times[norm][1], end-times[product][1],
            times[low][1]-times[low][0], times[gate][1]-times[gate][0],
            ts[2*m+5]-ts[2*m+1], ts[2*m+7]-ts[2*m+5])


def known_pairs(oracle, names, entries, gates):
    """This report uses only CUPTI grid times. Check every rank, site and position."""
    count = 4*len(entries)*len(gates)
    if any(len(oracle[arm, 0]) != count for arm in range(4)):
        raise ValueError("incomplete expert reader timeline")
    spec_oracle.history_report(entries, gates)
    print("KnownPair by arm, width (0 pooled), count. Us from value end to output, mixer,"
          " table, reader start/end, gather end, gate start/end and next sum start."
          " Release gap, start/end lead over gate, percent reader done before gate.")
    for (arm, rows), group in sorted(oracle.items()):
        print("KnownPair", names[arm], rows, len(group),
              *(f"{mean(x):.3f}" for x in zip(*group, strict=True)))


def compare(root, reference, wire, route_windows=False, oracle_only=False):
    if not identity(root) or not identity(wire):
        raise ValueError("missing rank snapshots")
    expected, entries, _ = load(wire, reference, wire=True)
    n = len(entries)
    gates, _, ranks, _, logs = live(root, reference, expected, entries, False,
                                   clock_only=True, timeline=True)
    names = schedule(logs)
    if oracle_only and names not in (*PAIR_STUDIES, INDEXED):
        raise ValueError("need a pair or indexed reader experiment")
    if names == INDEXED and route_windows:
        raise ValueError("indexed traces support single-GPU grid timestamps only")
    split_modes = (SPLIT, PREPARED, FEED, *OPENING_STUDIES)
    if names not in (ISSUE_QUERY, RESIDUAL, *split_modes) or gates != SLIDING:
        raise ValueError("unsupported timeline")
    sites_to_check = (1, 3) if names == RESIDUAL or names in OPENING_STUDIES else (3,)
    if names == OPENING:
        sites_to_check = (1,)
    values, intervals, widths = defaultdict(list), defaultdict(list), []
    consumers, per_site = defaultdict(list), defaultdict(list)
    handoffs = defaultdict(list)
    forks = defaultdict(list)
    projections = defaultdict(list)
    by_site = defaultdict(list)
    followers = defaultdict(list)
    milestones = defaultdict(list)
    from_value = defaultdict(list)
    oracle, sharing = defaultdict(list), defaultdict(list)
    releases, joins = defaultdict(list), defaultdict(list)
    openings, indexed, gatherings = defaultdict(list), defaultdict(list), defaultdict(list)
    auxiliary = defaultdict(list)
    if route_windows:
        from spec_route_windows import Routes, route_plan
        routes = Routes()
    for r, (lines, steps) in enumerate(zip(logs, ranks, strict=True)):
        extras = additions(lines, r, steps, n, names == RESIDUAL)
        if names in ORACLES:
            seed = spec_oracle.seed_nodes(lines, r, range(4), gates)
            for i in range(2*n):
                extras[i] = seed[steps[i][0][0]]
        added = auxiliary_readers(lines, r, steps, extras, names == SUPPLEMENT)
        graphs, kernels = records(lines, steps, extra_nodes=extras)
        shapes = {}
        for line in lines:
            if line.startswith("SPEC_SHAPE "):
                _, g, slots, rows, *sizes = map(int, line.split()[1:])
                shapes[g] = (slots, rows, sizes)
        plans = {g: layout(graphs[g], shapes[g]) for g in range(4)}
        opening = {g: opening_paths(graphs[g], bus, shapes[g]) for g, (bus, _) in plans.items()
                   if names in (SHARING, DIRECT, INDEXED)}
        if names == INDEXED:
            cases = {g: indexed_paths(graphs[g], plans[g][0], opening[g]) for g in plans}
            for i in range(2*n, len(steps)):
                (g, arm, _, _), _ = steps[i]
                for path in cases[g]:
                    sample = indexed_grid_times(kernels[i], path)
                    window = indexed_gather_times(kernels[i], path)
                    for width in (0, shapes[g][1]):
                        indexed[arm, width].append(sample)
                        gatherings[arm, width].append(window)
            print("Rank", r, "activities", sum(map(len, kernels)))
            continue
        if route_windows:
            routing = {g: route_plan(graphs[g], bus, shapes[g]) for g, (bus, _) in plans.items()}
        routers, paths, experts = {}, {}, {}
        if names in split_modes:
            # Each such native grid issues one prefetch per 128-byte
            # mixer line, divided among however many rows were captured.
            counts = {shapes[g][1]: sum("hc_decode_expand_collapse" in label
                                        for _, label, _ in graphs[g].values())
                      for g in plans}
            print("Rank", r, "native mixer grids by width", sorted(counts.items()))
            for g, (_, sites) in plans.items():
                for m, (pairs, _) in sites.items():
                    residual = pairs["Input"][1]
                    routers[g, m], = (k for k, (_, name, deps) in graphs[g].items()
                                      if "grouped_router" in name and residual in deps)
                    if names in (*ROUTER_STUDIES, *PROJECTION_STUDIES):
                        paths[g, m] = router_path(graphs[g], routers[g, m])
                        if names in PROJECTION_STUDIES:
                            bus = plans[g][0]
                            experts[g, m] = next_expert_path(graphs[g], paths[g, m], bus[m+4], bus[m+5])
        for i in range(2*n, len(steps)):
            (g, arm, _, _), ts = steps[i]
            bus, sites = plans[g]
            times = kernels[i]
            if opening and arm == 0:
                for group, paths_in_group in opening[g].items():
                    openings[group].extend(opening_times(times, path) for path in paths_in_group)
            if route_windows:
                routes.collect(arm, routing[g], times)
            if names in PAIR_STUDIES:
                for m, (pairs, _) in sites.items():
                    observation = spec_oracle.milestones(times, pairs, experts[g, m], arm,
                                                         sharing=names == SHARING,
                                                         select=paths[g, m][1] if names == DIRECT else None)
                    if names in (SHARING, DIRECT):
                        sample = spec_oracle.overlap(times, pairs, paths[g, m], experts[g, m])
                        release = spec_oracle.live_release(times, pairs, paths[g, m], experts[g, m])
                        unpack, table, late, _, _, gap, *_ = next_expert_times(times, experts[g, m])
                        join = (unpack, table, late, max(0, table-unpack), gap)
                        for width in (shapes[g][1], 0):
                            sharing[arm, width].append(sample)
                            releases[arm, width].append(release)
                            joins[arm, width].append(join)
                    oracle[arm, shapes[g][1]].append(observation)
                    oracle[arm, 0].append(observation)
            if oracle_only:
                continue
            offset, width = clock_fit(bus, times, ts)
            widths.append(width)
            for m, (pairs, nodes) in sites.items():
                cuts = spans(ts, m, times, nodes, offset)
                if m in added[g, arm]:
                    first, last = times[added[g, arm][m]]
                    output = times[pairs["Output"][2]][1]
                    router = times[routers[g, m]][0]
                    auxiliary[arm, shapes[g][1]].append(
                        ((first-output)/1000, (last-output)/1000, (last-first)/1000,
                         (router-last)/1000, 100*(last < router)))
                intervals[arm].append(tuple((b-a)/1000 for a, b in zip(cuts, cuts[1:]))
                                      + tuple((times[pairs[tag][2]][0]-times[pairs[tag][0][0]][0])/1000
                                              for tag in ("Gate", "Query", "Input")))
                args = m, ts, times, offset, pairs
                if names in OPENING_STUDIES:
                    if names == DRAIN:
                        handoffs[arm, shapes[g][1]].append(drain_grid_times(graphs[g], times, pairs))
                    if names in (*ROUTER_STUDIES, *PROJECTION_STUDIES):
                        handoffs[arm, shapes[g][1]].append(
                            router_grid_times(times, paths[g, m], pairs, bus[m+4]))
                        forks[arm, shapes[g][1]].append(
                            siblings(graphs[g], times, pairs, routers[g, m]))
                    if names in PROJECTION_STUDIES:
                        rows = shapes[g][1]
                        followers[arm, rows].append(next_expert_times(times, experts[g, m]))
                        delivery = ts[2*m+8]+offset
                        points = from_delivery(times, delivery, pairs, paths[g, m], experts[g, m])
                        milestones[arm, rows].append(points)
                        from_value[arm, rows].append(
                            value_times(times, delivery, pairs, experts[g, m]))
                        for tag in ("Low", "Input"):
                            readers, parent, child = pairs[tag]
                            start, ready = times[parent]
                            first, last = times[child]
                            read = max(times[r][1] for r in readers)
                            # Delivery of output gather (Low) or attention sum (Input).
                            origin = ts[2*m + (4 if tag == "Low" else 8)] + offset
                            by_site[arm, tag, m].append(tuple((x-origin)/1000
                                                             for x in (read, ready, first, last)))
                            projections[arm, tag, shapes[g][1]].append(
                                ((ready-start)/1000, (read-ready)/1000, (first-ready)/1000,
                                 100*(first < ready), (last-first)/1000, (last-ready)/1000,
                                 (last-start)/1000))
                    leads = opening_leads(times, pairs)
                    consumers[arm, shapes[g][1]].append(leads)
                    per_site[m, arm].append((leads[0], leads[1], leads[6], leads[9],
                                             (cuts[1]-cuts[0])/1000, (cuts[2]-cuts[1])/1000,
                                             *opening_grid_times(times, pairs)))
                elif routers:
                    consumers[arm, shapes[g][1]].append(split_times(times, pairs, routers[g, m]))
                if names != ISSUE_QUERY:
                    for j in sites_to_check:
                        values[j, arm].append(residual_times(*args, j))
                else:
                    values[0, arm].append(query_times(*args))
        print("Rank", r, "activities", sum(map(len, kernels)))
    if indexed:
        if any(len(indexed[a, 0]) != 4*n*len(INDEXED_SITES) for a in range(4)):
            raise ValueError("incomplete indexed timeline")
        print("IndexedGrid by arm, width (0 pooled), count. CUPTI us from down start to down end,"
              " accumulation end, output readers start/end, product end, gather end, Q_A start,"
              " KV_A end, key end, gate reader start/end, mixer end, low end, gate start/end."
              " Percent output and Q_A starts before down exit, Q_A before output product end,"
              " key done before low start and gate reader done before gate start.")
        for (arm, rows), group in sorted(indexed.items()):
            print("IndexedGrid", names[arm], rows, len(group),
                  *(f"{mean(x):.3f}" for x in zip(*group, strict=True)))
        print("IndexedGather by arm, width (0 pooled), count. CUPTI us from down start to low start,"
              " low gather start/end, norm end, Q_B read start/end, Q_B product start/end."
              " Gather duration, overlap with gate reader, gate product, Q_B reader."
              " Percent gate reader finished before gather.")
        for (arm, rows), group in sorted(gatherings.items()):
            print("IndexedGather", names[arm], rows, len(group),
                  *(f"{mean(x):.3f}" for x in zip(*group, strict=True)))
        return
    if sharing:
        print("ReaderOpening Drain by transition and count. Us from down exit to accumulation end,"
              " paired read start, output product end and gather end. Percent paired early."
              " Where present, Q_A start in us, percent before down end and before product end.")
        for group, samples in openings.items():
            print("ReaderOpening Drain", group, len(samples),
                  *(f"{mean(x):.3f}" for x in zip(*samples, strict=True)))
        print("ReaderOverlap by arm, width (0 pooled), count. Grid overlap in us with projection,"
              " router, gather, gate. Durations of reader, projection, router. Then consecutive"
              " costs from mixer exit to projection exit, gather start/end, gate start/end and"
              " next latent start. Last column is the total of those six costs.")
        for (arm, rows), group in sorted(sharing.items()):
            if len(group) != len(oracle[arm, rows]):
                raise ValueError("incomplete reader overlap timeline")
            print("ReaderOverlap", names[arm], rows, len(group),
                  *(f"{mean(x):.3f}" for x in zip(*group, strict=True)))
        print("ReaderRoute by arm, width (0 pooled), count. Us from mixer exit to projection end,"
              " select end, table start/end, reader start/end, gather start/end."
              " Percent of readers starting before table end.")
        for (arm, rows), group in sorted(releases.items()):
            print("ReaderRoute", names[arm], rows, len(group),
                  *(f"{mean(x):.3f}" for x in zip(*group, strict=True)))
        print("ReaderJoin by arm, width (0 pooled), count. Us from gather end to unpack and"
              " table end. Percent table ends later, mean positive excess including zeros,"
              " signed gap from later grid end to first expert grid start.")
        for (arm, rows), group in sorted(joins.items()):
            print("ReaderJoin", names[arm], rows, len(group),
                  *(f"{mean(x):.3f}" for x in zip(*group, strict=True)))
    if oracle_only:
        print("CUPTI grid times only. No exchange clock alignment or cross-clock measurements.")
        known_pairs(oracle, names, entries, gates)
        return
    print("Maximum feasible offset width us", max(widths)/1000)
    print("CUPTI single rotation only. Times in us. Early is percent.")
    if names != ISSUE_QUERY:
        print("Site Arm       Count   Wire   HC entry  HC exit   Early  Product start/end     Local    Through expert")
    else:
        print("Site Arm       Count   Start vs Low end   Span  End vs Norm/Query end   Low    Gate   Opening   Middle")
    for (j, arm), samples in sorted(values.items()):
        units = [1 if j and k == 3 else 1000 for k in range(8)]
        print(f"{j:4} {names[arm]:10} {len(samples)}",
              *(f"{mean(field)/scale:8.2f}" for field, scale in zip(zip(*samples), units, strict=True)))
    print("Disjoint phases then reader start leads in us", *STAGES, "GateRead QueryRead InputRead")
    for arm in range(4):
        print(f"{names[arm]:10}", *(f"{mean(field):6.2f}" for field in zip(*intervals[arm])))
    if consumers:
        if names in OPENING_STUDIES:
            print("Rows, paired reader lead, Q_A start lead, percent early, KV_A end vs residual,"
                  " percent late, low exit vs residual, gate read start/end leads, percent late, gate span")
        else:
            print("Relative to residual exit, us. Rows, reader end, percent late,"
                  " projection start/end, router end. Last column is reader start vs attention output exit.")
        for (arm, rows), group in sorted(consumers.items()):
            print(f"{names[arm]:10} {rows}", *(f"{mean(x):7.2f}" for x in zip(*group)))
    if names == DRAIN:
        print("Down span, then us from down exit to previous reader end, accumulation end,"
              " sum start, paired and Q_A starts, paired and KV_A ends, gate reader start,"
              " hybrid and gate product ends, percent both readers early")
    if names in (*ROUTER_STUDIES, *PROJECTION_STUDIES):
        print("Mixer span, router start vs mixer exit, percent early, router span,"
              " router, selection, table, input product and gather ends vs mixer exit,"
              " expert reader and first expert grid start/end vs gather exit, us")
    if projections:
        print("Consumer by arm, site, width and count. Mixer span, reader end and consumer start"
              " vs mixer end, percent early, consumer span, consumer end vs mixer end and start, us")
        for (arm, tag, rows), group in sorted(projections.items()):
            print("Consumer", names[arm], tag, rows, len(group), *(f"{mean(x):.3f}" for x in zip(*group)))
        print("ProjectionSite by arm, consumer, exchange and count. Reader end, mixer end,"
              " consumer start and end in us relative to delivery.")
        for (arm, tag, m), group in sorted(by_site.items()):
            print("ProjectionSite", names[arm], tag, m, len(group),
                  *(f"{mean(x):.3f}" for x in zip(*group, strict=True)))
    if followers:
        print("NextExpert by arm, width and count. Unpack and route table ends vs gather exit,"
              " percent route last, reader lead before expert. Partition in us from gather exit"
              " through last parent, gate start, gate, down start, down, accumulation,"
              " latent start, then total.")
        for (arm, rows), group in sorted(followers.items()):
            print("NextExpert", names[arm], rows, len(group), *(f"{mean(x):.3f}" for x in zip(*group)))
    if auxiliary:
        print("RouterRead arm, width, count, start/end vs attention output exit, duration,"
              " lead before router in us, percent finished before router")
        for (arm, rows), group in sorted(auxiliary.items()):
            print("Auxiliary", names[arm], rows, len(group), *(f"{mean(x):.3f}" for x in zip(*group)))
    if oracle:
        known_pairs(oracle, names, entries, gates)
    if milestones:
        print("FromValue by arm, width and count. Microseconds from the attention value grid end"
              " to output grid end, reduction exit, reader start, gate start/end and latent start.")
        for (arm, rows), group in sorted(from_value.items()):
            print("FromValue", names[arm], rows, len(group),
                  *(f"{mean(x):.3f}" for x in zip(*group, strict=True)))
        print("FromDelivery by arm, width and count. Microseconds from attention reduction exit to"
              " mixer and input end, router start/end, selection and table end, reader start/end,"
              " gather end, gate start/end, down end and next latent start. Width 0 pools all rows.")
        for arm in range(4):
            pool = [x for (a, _), data in milestones.items() if a == arm for x in data]
            for rows, group in [(0, pool)] + [(r, data) for (a, r), data in sorted(milestones.items())
                                              if a == arm]:
                print("FromDelivery", names[arm], rows, len(group),
                      *(f"{mean(x):.3f}" for x in zip(*group, strict=True)))
    if handoffs:
        for (arm, rows), group in sorted(handoffs.items()):
            print("Handoff", names[arm], rows, len(group), *(f"{mean(x):.3f}" for x in zip(*group)))
    if forks:
        print("Other router parent end and input start vs mixer exit, input span,"
              " router start vs input start, percent router first, overlap in us")
        for (arm, rows), group in sorted(forks.items()):
            print("Siblings", names[arm], rows, len(group), *(f"{mean(x):.3f}" for x in zip(*group)))
    if route_windows:
        routes.report(names, n)
        if forks:
            print("Router grids before mixer exit, total grids and earliest relative start in us")
            for arm, name in enumerate(names):
                starts = [x[1] for (a, _), records_for_width in handoffs.items() if arm == a
                          for x in records_for_width]
                print("Earliest", name, sum(t < 0 for t in starts), len(starts), f"{min(starts):.3f}")
    if per_site:
        print("Site, arm, paired reader lead clipped at zero, Q_A lead, gate read lead,"
              " gate span, latent sum, paired projection after sum, paired grid duration,"
              " paired grid end minus sum grid end, gate read and product starts"
              " relative to latent sum grid start in us")
        for (m, arm), group in sorted(per_site.items()):
            print("Site", m, names[arm], *(f"{mean(x):.3f}" for x in zip(*group)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--route-windows", action="store_true",
                       help="time expert choice and input delivery at all 41 target layers")
    group.add_argument("--reader-only", "--oracle-only", dest="oracle_only", action="store_true",
                       help="measure the selected readers with CUPTI times only, without exchange timestamps")
    for key in ("root", "reference", "wire"):
        parser.add_argument(key, type=Path)
    compare(**vars(parser.parse_args()))
