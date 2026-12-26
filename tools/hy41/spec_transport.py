#!/usr/bin/env python3
"""Join TP4 transport observations to all 239 exchanges in each DFly verification step."""

import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

from dependency_report import parse
from replay_report import last_session
from spec_report import MESSAGES, intervals, phases, report


def pair_delays(samples):
    """Mean post-to-observation time in both directions, canceling clock origins locally."""
    if len(samples) != 4 or any(len(s.posts) != len(s.arrivals) or
                                len(s.posts) not in (3, 6) for s in samples):
        raise ValueError("need peer observations on all four ranks")
    lanes = len(samples[0].posts) // 3
    if any(len(s.posts) != lanes * 3 for s in samples):
        raise ValueError("inconsistent rail counts")

    def local(rank, peer):
        # The bus lists the three peers in rank order, omitting self.
        first = (peer - int(peer > rank)) * lanes
        s = samples[rank]
        return sum(s.arrivals[j] - s.posts[j] for j in range(first, first + lanes))

    return tuple((local(a, b) + local(b, a)) / (2 * lanes) for a, b in combinations(range(4), 2))


def check_window(sizes, stamps, keys, samples):
    if len(keys) != len(samples) or len(keys) != len(sizes) or len(stamps) != 2 * len(keys) + 2:
        raise ValueError("incomplete transport window")
    for j, (size, key, sample) in enumerate(zip(sizes, keys, samples)):
        _, _, node, kind, elems, _ = key
        if node != j or size != (-elems if kind == 1 else elems):
            raise ValueError(f"wrong exchange at node {j}")
        if (sample.start, sample.done) != (stamps[2*j + 1], stamps[2*j + 2]):
            raise ValueError(f"transport and graph clocks disagree at node {j}")


def checked_traces(root, reference, inspect=None):
    """Validate the graph and the transport before joining optional rank-local traces."""
    paths = ["condition.json", "free1.json"]
    graphs, ranks = report(root, reference, paths, False)
    condition, measured = [phases(root / path) for path in paths]
    if any(len(group) != 1 or group[0]["concurrency"] != 1 for group in (condition, measured)):
        raise ValueError("expected two single-client bursts")
    n = measured[0]["engine"]["decode_steps"]
    if n < 3:
        raise ValueError("need interior steps")
    total = len(ranks[0])
    transport, expected = [], None
    for r, rank in enumerate(ranks):
        raw = last_session(root / f"serve_r{r}.log")
        keys, samples, clock = parse(raw, r, shape=(total, MESSAGES))
        if expected is not None and keys != expected:
            raise ValueError("ranks disagree on generations or message geometry")
        expected = keys
        for i, ((graph, _, _, _), stamps) in rank.items():
            span = slice(i * MESSAGES, (i + 1) * MESSAGES)
            check_window(graphs[graph][2], stamps, keys[span], samples[span])
        transport.append(samples)
        if inspect is not None:
            inspect(r, rank, clock, raw)
        print(f"Rank {r} checked {len(keys)} messages, max clock half bracket "
              f"{max(clock.radius):.0f} ns")
    return n, graphs, ranks, transport


def load(root, reference):
    n, graphs, ranks, transport = checked_traces(root, reference)
    names = {g: intervals(*shape)[1::2] for g, shape in graphs.items()}
    total = len(ranks[0])
    groups = defaultdict(list)
    for i in range(total - n + 1, total - 1):
        graph = ranks[0][i][0][0]
        for j, name in enumerate(names[graph]):
            groups[name].append(tuple(data[i * MESSAGES + j] for data in transport))
    return n - 2, groups


def describe(steps, groups):
    print(f"{steps} measured interior steps. Mean µs per exchange across four ranks.")
    print("Exchange    Count   Stage  Notify   Issue  Remote  Spread    Tail   Total  ms/step")
    pairs = {}
    for name, rows in groups.items():
        parts = [mean(col) / 1000 for col in zip(*(s.intervals() for row in rows for s in row))]
        total = sum(parts)
        print(f"{name:11} {len(rows):5}", *(f"{v:7.3f}" for v in parts),
              f"{total:7.3f} {total * len(rows) / steps / 1000:8.4f}")
        if all(len(row[0].arrivals) > 1 for row in rows):
            pairs[name] = [mean(col) / 1000 for col in zip(*(pair_delays(row) for row in rows))]
    print("Mean µs between post and observation over both directions and active rails")
    print("Exchange   ", *(f"{a}-{b}".rjust(7) for a, b in combinations(range(4), 2)))
    for name, row in pairs.items():
        print(f"{name:11}", *(f"{v:7.3f}" for v in row))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    describe(*load(args.directory, args.reference))
