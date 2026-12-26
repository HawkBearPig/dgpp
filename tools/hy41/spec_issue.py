#!/usr/bin/env python3
"""Join complete CUPTI graphs, native exchange clocks and optional calibrated L2 samples."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from kernel_report import layers, records
from phase_report import Counters, align_clock
from replay_report import last_session
from spec_calendar import burst_misses, clock_markers
from spec_interval import SLIDING, identity
from spec_report import check_hybrid_counts, phases, report, same_scalar_work, summary
from spec_stream import load

STAGES = ("Latent", "Hybrid", "OutGather", "Low", "LowGather", "Normalize", "Query",
          "Context", "Output", "AttnSum", "Input", "InGather")


def layout(graph, shape):
    """Find both ends of each immutable read by following the native fork and join."""
    children = defaultdict(list)
    bus = {}
    for node, (i, _, parents) in graph.items():
        if i >= 0:
            bus[i] = node
        for parent in parents:
            children[parent].append(node)

    def only(nodes, label):
        matches = [n for n in nodes if label in graph[n][1]]
        if len(matches) != 1:
            raise ValueError(f"ambiguous {label} assignment")
        return matches[0]

    def series(src, count):
        result = []
        for j in range(count):
            src = only([n for n in children[src] if j or len(graph[n][2]) == 2], "l2_prefetch")
            result.append(src)
        return result

    _, rows, sizes = shape
    attn = {graph[v["Gather"]][0]: v for label, v in layers(graph, rows, sizes)
            if label == "Sliding"}
    plans = {}
    for m in SLIDING:
        v = attn[m+2]
        hybrid = only(graph[bus[m+1]][2], "hybrid_packed")
        source = only(graph[bus[m]][2], "accum_ordered")
        low = only(graph[v["Low"]][2], "expand_collapse")
        query = only(graph[bus[m+3]][2], "l2_prefetch")
        ffn = only(graph[bus[m+4]][2], "packed_narrow")
        residual = only(graph[ffn][2], "expand_collapse")
        router = only(children[residual], "grouped_router")
        if (graph[query][2] != (v["Low"],) or bus[m] not in graph[hybrid][2]
                or bus[m+1] not in graph[low][2] or bus[m+3] not in graph[residual][2]):
            raise ValueError("unexpected input producers")
        q, kv, gate = series(hybrid, 3)
        inputs = ([only(children[v["Output"]], "prefetch_ffn_input")] if rows >= 3
                  else series(v["Output"], 3))
        # Reader list, activation producer, consumer. A read that still
        # runs when a product starts can already have supplied some tiles.
        pairs = {"Hybrid": (series(source, 2), bus[m], hybrid),
                 "Low": ([q, kv], low, v["Low"]),
                 "Gate": ([gate], low, v["Gate"]),
                 "Query": ([query], v["Norm"], v["Query"]),
                 "Output": ([v["OutputRead"]], v["Value"], v["Output"]),
                 "Input": (inputs, residual, ffn)}
        if rows > 1:
            # This is one reader covering both sets of weights. Its end
            # is neither the last key request nor the first value request.
            prior = only(graph[v["Absorb"]][2], "rotate_qu")
            pairs["KV/Key"] = ([v["KVRead"]], prior, v["Absorb"])
            pairs["KV/Value"] = ([v["KVRead"]], v["Merge"], v["Value"])
        else:
            pairs["Router"] = ([only(graph[bus[m+4]][2], "l2_prefetch")], residual, router)
        plans[m] = pairs, v
    return bus, plans


def spans(ts, m, times, nodes, offset):
    """Use GT start/done on transfers. Split the attention span at three kernel exits."""
    e = 2*m+1
    start = list(ts[e:e+10])
    inside = [times[nodes[k]][1]-offset for k in ("Norm", "Query", "Value")]
    cuts = start[:6] + inside + start[6:]
    if any(a > b for a, b in zip(cuts, cuts[1:])):
        raise ValueError("clock registration or attention order failure")
    return cuts


def leads(times, readers, producer, consumer):
    lo, hi = min(times[n][0] for n in readers), max(times[n][1] for n in readers)
    start, end = times[consumer]
    ready = times[producer][1]
    return ((hi-lo)/1000, (start-lo)/1000, (ready-hi)/1000, (start-hi)/1000, (end-hi)/1000,
            100*(hi <= start), 100*(lo >= start), 100*(hi > end))


def clock_fit(bus, times, ts):
    # Each pair of internal GT stamps is nested inside its CUPTI grid.
    # Neither endpoint is an equality. Admission can precede the grid
    # wait and retirement can lag the internal completion store.
    lower = max(times[bus[i]][0]-ts[2*i+1] for i in range(239))
    upper = min(times[bus[i]][1]-ts[2*i+2] for i in range(239))
    if lower > upper or upper-lower > 5000:
        raise ValueError(f"ambiguous clock registration [{lower}, {upper}]")
    return (lower+upper)//2, upper-lower


def profile(root, reference, wire, counters=None):
    if not all(identity(p) for p in (root, wire)):
        raise ValueError("require process snapshots")
    shapes, ranks = report(root, reference, ["series.json"], False, check_only=True)
    expected, entries, _ = load(wire, reference, wire=True)
    bursts = phases(root/"series.json")
    n = len(entries)
    if (len(bursts) != 3 or len(ranks[0]) != 3*n or
            any(item["engine"]["decode_steps"] != n for item in bursts)):
        raise ValueError("expected one conditioning and two matching bursts")
    for b in (1, 2):
        path = [(shapes[g], a, z) for i in range(b*n, (b+1)*n)
                for g, _, a, z in [ranks[0][i][0]]]
        if not same_scalar_work(expected, (bursts[b], path)):
            raise ValueError("different timeline and wire workload")
    if counters and (len(counters) != 4 or len({p.resolve() for p in counters}) != 4):
        raise ValueError("need four distinct counter files")
    timing, reader = defaultdict(list), defaultdict(list)
    fits = []
    print(root.name, "instrumented ms/step", round(summary(bursts[1:])[2], 4))
    for r, steps in enumerate(ranks):
        lines = last_session(root/f"serve_r{r}.log").splitlines()
        check_hybrid_counts(lines, r, shapes)
        graphs, kernels = records(lines, steps)
        plans = {g: layout(graphs[g], shapes[g]) for g in {v[0][0] for v in steps.values()}}
        if counters:
            with counters[r].open() as f:
                pm = Counters(f)
            marks = clock_markers(lines, r, n, replies=3)
        for b in (1, 2):
            if counters:
                lo, hi = b*n, (b+1)*n-1
                data = {(1, "PHASES"): {n: steps[lo][1], 2*n-1: steps[hi][1]},
                        (1, "CALIBRATE"): {n: marks["CALIBRATE"][lo]},
                        (1, "PULSES"): {n: marks["PULSES"][lo], 2*n-1: marks["PULSES"][hi]}}
                convert = align_clock(r, 1, pm, data, n)
                burst_misses(pm, convert, steps, lo, n)
            for i in range(b*n, (b+1)*n):
                (g, _, _, _), ts = steps[i]
                bus, windows = plans[g]
                times = kernels[i]
                offset, width = clock_fit(bus, times, ts)
                fits.append(width)
                for m, (pairs, v) in windows.items():
                    for key, args in pairs.items():
                        reader[key].append(leads(times, *args))
                    c = spans(ts, m, times, v, offset)
                    for key, x, y in zip(STAGES, c[:-1], c[1:], strict=True):
                        vals = ()
                        if counters:
                            a, z = convert(x), convert(y)
                            vals = tuple(pm.at(z+j)-pm.at(a+j) for j in (0, -5000, 5000))
                        timing[key].append((y-x, *vals))
    print("Median/max feasible clock offset range us", median(fits)/1000, max(fits)/1000)
    print("Reader  Count    Span   Start lead  Producer lead  Grid lead  End lead  Done %  Late %  After end %")
    for key, values in reader.items():
        print(f"{key:9} {len(values):5}", *(f"{mean(d):8.2f}" for d in zip(*values)))
    print("Phase    Duration us  MB misses   GB/s and -5/+5 us")
    for key, values in timing.items():
        ns, *traffic = map(mean, zip(*values))
        line = f"{key:10} {ns/1000:7.2f}"
        if traffic:
            line += f" {traffic[0]/1e6:8.3f}" + "".join(f" {v/ns:8.2f}" for v in traffic)
        print(line)
    combined = [tuple(map(mean, zip(*vs))) for vs in timing.values()]
    ns, *mb = map(sum, zip(*combined))
    print("Total us, MB with offsets", round(ns/1000, 3), *(round(v/1e6, 3) for v in mb))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "reference", "wire"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--counters", type=Path, nargs=4)
    profile(**vars(parser.parse_args()))
