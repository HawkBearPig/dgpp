#!/usr/bin/env python3
"""Locate overlapping attention and feed-forward reads on scalar TP4 speculation graphs."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from replay_report import last_session, signature
from spec_report import phases, rank_data, summary


def records(lines, steps, *, extra_nodes=None):
    """Check every kernel in each correlation group against the captured graph."""
    nodes, groups, launches = {}, defaultdict(dict), defaultdict(dict)
    count = None
    for line in lines:
        if line.startswith("KN "):
            _, graph, node, bus, x, y, threads, name, *parents = line.split()
            graph, node, bus = map(int, (graph, node, bus))
            parents = tuple(map(int, parents))
            if node in nodes or any(p not in groups[graph] for p in parents):
                raise ValueError("duplicate node or unknown dependency")
            nodes[node] = graph
            groups[graph][node] = (bus, name, parents)
        elif line.startswith("KT "):
            node, launch, start, end = map(int, line.split()[1:])
            if not 0 < start < end or node in launches[launch]:
                raise ValueError("invalid kernel timestamps or duplicate activity")
            launches[launch][node] = start, end
        elif line.startswith("KT_COUNT "):
            if count is not None:
                raise ValueError("duplicate kernel count")
            count = int(line.split()[1])
    if not count or count != sum(map(len, launches.values())) or len(steps) != len(launches):
        raise ValueError("missing activity data or unexpected graph launches")
    ordered = sorted(launches.values(), key=lambda times: min(times.values()))
    previous = 0
    for i, times in enumerate(ordered):
        (graph, arm, _, _), _ = steps[i]
        want = groups[graph].keys()
        if extra_nodes is not None:
            want = want | extra_nodes[i]
        if ((arm and extra_nodes is None) or times.keys() != want
                or min(times.values())[0] < previous):
            raise ValueError("wrong graph, incomplete activity or overlapping steps")
        previous = max(end for _, end in times.values())
    return groups, ordered


def layers(graph, rows, sizes, reductions=False):
    """Walk real dependencies to locate each product, avoiding ordering assumptions."""
    children = defaultdict(list)
    bus = {}
    for n, (i, name, parents) in graph.items():
        if i >= 0:
            if i in bus:
                raise ValueError("duplicate bus node")
            bus[i] = n
        for p in parents:
            children[p].append(n)
    if sorted(bus) != list(range(239)):
        raise ValueError("expected 239 exchanges")

    def only(nodes, label):
        matched = [n for n in nodes if label in graph[n][1]]
        if len(matched) != 1:
            raise ValueError(f"expected one {label} node, got {len(matched)}")
        return matched[0]

    def parent(n, label):
        return only(graph[n][2], label)

    def window(index, producer, count):
        consumer = parent(bus[index + 1], "packed_narrow_kernel")
        path = parent(consumer, "expand_collapse") if count == 3 else consumer
        if bus[index] not in graph[path][2]:
            raise ValueError("projection does not follow the expected reduction")
        fields = dict(Producer=producer, Reduction=bus[index], Consumer=consumer)
        node = producer
        for j in range(count):
            # The separate one-row router reader has only the projection
            # parent. Follow the chain of reads on the prefetch stream.
            candidates = children[node]
            if j == 0:
                candidates = [c for c in candidates if len(graph[c][2]) == 2]
                if count == 3 and any("prefetch_ffn_input" in graph[c][1] for c in candidates):
                    fields["Read1"] = only(candidates, "prefetch_ffn_input")
                    break
            node = only(candidates, "l2_prefetch_kernel")
            fields[f"Read{j+1}"] = node
        return fields

    result, windows = [], []
    for i, size in enumerate(sizes[:216]):
        if size not in (-1600 * rows, -1728 * rows):
            continue
        low = parent(bus[i], "packed_narrow_kernel")
        gate = only(children[low], "packed_narrow_kernel")
        unpack = only(children[bus[i]], "unpack_low")
        norm = only(children[unpack], "norm_append_kernel")
        high = only(children[norm], "packed_narrow_kernel")
        out = parent(bus[i + 1], "packed_narrow_kernel")
        value = parent(out, "vout_stage_kernel")
        merge = parent(value, "merge_kernel")
        mla = parent(merge, "mla_kernel")
        absorb = parent(mla, "absorb_narrow_kernel")
        prior, = graph[absorb][2]
        reader = only(children[norm] + children[prior], "l2_prefetch_kernel")
        kv = [n for n in children[bus[i]] if
              "l2_prefetch_kernel" in graph[n][1] or "prefetch_kv_b" in graph[n][1]]
        if len(kv) > 1 or (kv and kv[0] not in graph[out][2]) or gate not in graph[value][2]:
            raise ValueError("unexpected KV-B or gate dependencies")
        fields = dict(Low=low, Gate=gate, Gather=bus[i], Unpack=unpack, Norm=norm,
                      Query=high, Absorb=absorb, MLA=mla, Merge=merge, Value=value,
                      OutputRead=reader, Output=out, Reduction=bus[i + 1])
        if kv:
            fields["KVRead"] = kv[0]
        result.append(("Sliding" if size == -1600 * rows else "Indexed", fields))
        if reductions and sizes[i+1:i+5] == [rows * x for x in (3072, -3072, 1536, -3072)]:
            accumulation = parent(bus[i+3], "accum_ordered_vec_kernel")
            windows.append(("AttnSum", window(i+1, out, 3)))
            windows.append(("Latent", window(i+3, accumulation, 2)))
    if len(result) != 42:
        raise ValueError("missing attention layers")
    if reductions and len(windows) != 82:
        raise ValueError("missing feed-forward reduction windows")
    return result + windows


def measure(nodes, times):
    start = {key: times[n][0] for key, n in nodes.items()}
    end = {key: times[n][1] for key, n in nodes.items()}
    duration = {key: end[key] - start[key] for key in nodes}
    if "Producer" in nodes:
        for key in nodes:
            if key != "Producer":
                duration[key + "Start"] = start[key] - end["Producer"]
        last = "Read3" if "Read3" in nodes else "Read2" if "Read2" in nodes else "Read1"
        duration["ReadLead"] = start["Consumer"] - end[last]
        duration["ReadAfterSum"] = end[last] - end["Reduction"]
        duration["ConsumerAfterSum"] = end["Consumer"] - end["Reduction"]
        return duration
    # Positive lead means the last block of the reader finished before the consumer started.
    duration["GateLead"] = start["Value"] - end["Gate"]
    duration["OutputLead"] = start["Output"] - end["OutputRead"]
    duration["OutputStartDelta"] = start["Output"] - start["OutputRead"]
    duration["LayerSpan"] = end["Reduction"] - start["Low"]
    if "KVRead" in nodes:
        duration["KVLead"] = start["Absorb"] - end["KVRead"]
    return duration


def report(root, reference, reductions=False):
    graphs, ranks = rank_data(root)
    first, = phases(root / "condition.json")
    burst, = phases(root / "free1.json")
    ref, = phases(reference)
    for item in (first, burst):
        summary([item])
        if item["concurrency"] != 1 or signature(item)[3:] != signature(ref)[3:]:
            raise ValueError("expected scalar cold requests matching the reference")
    skip = first["engine"]["decode_steps"]
    if skip + burst["engine"]["decode_steps"] != len(ranks[0]):
        raise ValueError("unexpected extra steps")
    groups = defaultdict(lambda: defaultdict(list))
    for rank, steps in enumerate(ranks):
        lines = last_session(root / f"serve_r{rank}.log").splitlines()
        graph_nodes, launched = records(lines, steps)
        tables = {}
        for i in range(skip, len(steps)):
            (graph, _, _, _), _ = steps[i]
            slots, rows, sizes = graphs[graph]
            if slots != 1:
                raise ValueError("expected scalar graphs")
            if graph not in tables:
                tables[graph] = layers(graph_nodes[graph], rows, sizes, reductions)
            for kind, nodes in tables[graph]:
                for field, ns in measure(nodes, launched[i]).items():
                    groups[rows, kind][field].append(ns / 1000)
    print("Overlapping intervals in us. Positive lead means the reader finished first.")
    if reductions:
        print("AttnSum and Latent start offsets use producer completion as zero.")
    print("Rows Type     Interval           Count     Mean   Median")
    for (rows, kind), group in sorted(groups.items()):
        for key, values in group.items():
            print(f"{rows:4} {kind:8} {key:18} {len(values):5} {mean(values):8.2f} {median(values):8.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("reference", type=Path, help="release free1.json")
    parser.add_argument("--reductions", action="store_true",
                        help="time the readers and consumers around the 82 routed-layer reductions")
    args = parser.parse_args()
    report(args.log, args.reference, args.reductions)
