#!/usr/bin/env python3
"""Account for full Hy4.1 TP4 speculative steps and compare matched branch schedules."""

import argparse
from array import array
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean, median

from phase_report import labels
from replay_report import last_session, signature

MESSAGES = 239
# Modify the two light reads only on one-request, 2–4 target-row graphs.
ARMS = ("Query", "Neither", "Both", "Router")
ATTENTION = ("Both", "KV-B", "Early O", "Neither")


def replay_arms(root, graphs):
    expected = {g for g, (slots, rows, _) in graphs.items() if slots == 1 and rows >= 2}
    modes = set()
    for rank in range(4):
        log = last_session(root / f"serve_r{rank}.log")
        observed = set()
        for line in log.splitlines():
            if line.startswith("SPEC_CRITICAL "):
                raise ValueError("use spec_critical.py for the dependency experiment")
            if line.startswith("SPEC_INTERVAL "):
                raise ValueError("use spec_interval.py for the five-exchange study")
            if line.startswith("SPEC_STAGED "):
                raise ValueError("use spec_staged.py for full-reply projection schedules")
            if line.startswith("SPEC_WAVE "):
                raise ValueError("use spec_wave.py for exchange-triggered producer schedules")
            if line.startswith("SPEC_CALENDAR "):
                raise ValueError("use spec_calendar.py for the fixed-weight schedule")
            if line.startswith("SPEC_ATTENTION "):
                owner, graph = map(int, line.split()[1:])
                if owner != rank or graph in observed:
                    raise ValueError("invalid attention experiment marker")
                observed.add(graph)
        if observed and observed != expected:
            raise ValueError("incomplete attention experiment")
        modes.add(ATTENTION if observed else ARMS)
    if len(modes) != 1:
        raise ValueError("ranks disagree on speculative experiment")
    return modes.pop()


def intervals(slots, rows, sizes):
    """Name disjoint time intervals, from graph entry through the next draft."""
    if not (1 <= slots <= 8 and slots <= rows <= 4 * slots and len(sizes) == MESSAGES):
        raise ValueError("expected the TP4 depth-three graph")
    target = sizes[:216]
    if any(v % rows for v in target) or sizes[216] != 3068 * rows + 36:
        raise ValueError("unexpected target or verifier size")
    # The target model uses the same first 216 exchanges as plain decode.
    names = labels([v // rows for v in target] + [3068], detail=True)[:433]
    tail = [-3072] + [-4800, 9216, 9216] * 5 + [-3072, 36] * 3
    if sizes[217:] != [slots * v for v in tail]:
        raise ValueError("unrecognized DFly layout")
    names.extend(["Verifier", "Stage", "Fusion", "DraftInput"])
    names.extend(["DraftLow", "DraftAttn", "DraftSum", "DraftMLP", "DraftOut", "DraftInput"] * 5)
    # First correction preparation and the draft vocabulary projection
    # share the interval after the final draft block.
    names[-1] = "DraftHead"
    names.extend(["CorrGather", "Correct", "Winner", "Prepare"] * 3)
    names[-1] = "Publish"
    return names


def parse(lines, rank):
    graphs, steps = {}, {}
    staged = set()
    previous = 0
    for line in lines:
        if line.startswith("SPEC_SHAPE "):
            r, graph, slots, rows, *sizes = map(int, line.split()[1:])
            if r != rank or graph in graphs:
                raise ValueError("wrong rank or repeated shape")
            graphs[graph] = slots, rows, sizes
            intervals(slots, rows, sizes)
        elif line.startswith("SPEC_CRITICAL "):
            r, graph, rows, mode, audit = map(int, line.split()[1:])
            if (r != rank or graph in staged or graph not in graphs or graphs[graph][:2] != (1, rows)
                    or mode not in range(7) or audit not in (0, 1)):
                raise ValueError("invalid dependency experiment marker")
            staged.add(graph)
        elif line.startswith("SPEC_INTERVAL "):
            r, graph, rows, check, windows, readers, size, words, *layout = map(int, line.split()[1:])
            if (r != rank or graph in staged or graph not in graphs or
                    graphs[graph][:2] != (1, rows) or check not in (0, 1) or windows not in (1, 28)
                    or len(layout) != windows*2 or min(readers, size, words) <= 0):
                raise ValueError("invalid five-exchange graph marker")
            staged.add(graph)
        elif line.startswith("SPEC_WAVE "):
            r, graph, rows, gathers, ranges, windows, size, lead = map(int, line.split()[1:])
            if (r != rank or graph in staged or graph not in graphs or
                    graphs[graph][:2] != (1, rows) or (gathers, windows) != (137, 176) or
                    ranges != (300 if rows >= 3 else 382) or size <= 0 or lead not in (0, 1)):
                raise ValueError("invalid producer graph marker")
            staged.add(graph)
        elif line.startswith("SPEC_CALENDAR "):
            r, graph, slots, rows, readers, size, windows, moved, reserve = map(int, line.split()[1:])
            if (r != rank or graph in staged or graph not in graphs or slots != 1 or
                    graphs[graph][:2] != (slots, rows) or min(readers, size, windows) <= 0 or
                    not 0 <= moved <= size or reserve < 0):
                raise ValueError("invalid calendar graph marker")
            staged.add(graph)
        elif line.startswith("SPEC_STAGED "):
            r, graph, rows, layers, readers = map(int, line.split()[1:])
            if (r != rank or graph in staged or graph not in graphs or
                    graphs[graph][:2] != (1, rows) or (layers, readers) != (41, 82)):
                raise ValueError("invalid staged output graph marker")
            staged.add(graph)
        elif line.startswith("SPEC_STEP "):
            r, graph, i, arm, start, end, begin, done, *edges = map(int, line.split()[1:])
            if r != rank or i in steps or not 0 <= arm < len(ARMS):
                raise ValueError("invalid step identity")
            ts = array("Q", [begin, *edges, done])
            if (len(ts) != 2 * MESSAGES + 2 or begin >= done or
                    any(a > b for a, b in zip(ts, ts[1:]))):
                raise ValueError("invalid speculative timestamps")
            steps[i] = (graph, arm, start, end), ts
    if not steps or sorted(steps) != list(range(len(steps))):
        raise ValueError("incomplete speculative trace")
    for i in range(len(steps)):
        (graph, arm, start, end), ts = steps[i]
        if graph not in graphs or ts[0] < previous:
            raise ValueError("unknown graph or overlapping steps")
        slots, rows, _ = graphs[graph]
        if slots == 1:
            if not (start >= 0 and 1 <= end - start <= rows):
                raise ValueError("invalid scalar advance")
        elif start != -1 or end != -1:
            raise ValueError("unexpected batch cursor")
        if arm and (slots != 1 or (rows < 2 and graph not in staged)):
            raise ValueError("intervention outside scalar replay")
        previous = ts[-1]
    return graphs, steps


def rank_data(root):
    streams = [(root / f"serve_rank{i}.ops").read_bytes() for i in range(4)]
    if not streams[0] or len(set(streams)) != 1:
        raise ValueError("missing or different operation streams")
    ranks = []
    for rank in range(4):
        data = parse(last_session(root / f"serve_r{rank}.log").splitlines(), rank)
        if ranks and (data[0] != ranks[0][0] or data[1].keys() != ranks[0][1].keys() or
                      any(step[0] != ranks[0][1][i][0] for i, step in data[1].items())):
            raise ValueError("ranks disagree on graph, position, schedule or advance")
        ranks.append(data)
    return ranks[0][0], [r[1] for r in ranks]


def check_hybrid_counts(lines, rank, graphs):
    expected = {g: 41 if slots == 1 else 0 for g, (slots, _, _) in graphs.items()}
    if {rows for slots, rows, _ in graphs.values() if slots == 1} != {1, 2, 3, 4}:
        raise ValueError("incomplete set of scalar captures")
    seen = {}
    for s in lines:
        if s.startswith("SPEC_HYBRID_OUTPUTS "):
            owner, graph, n = map(int, s.split()[1:])
            if owner != rank or graph in seen:
                raise ValueError("wrong owner or duplicate output count")
            seen[graph] = n
    if expected != seen:
        raise ValueError("expected 41 hybrid projections per scalar graph and zero elsewhere")


def summary(items):
    """Combine full unprofiled bursts. Count committed IDs, including any final truncation."""
    engines = [p["engine"] for p in items]
    for p in items:
        signature(p)
        e = p["engine"]
        spec = e.get("spec_decode", {})
        if (len(spec.get("attempts", [])) != 3 or len(spec.get("accepts", [])) != 3 or
                not 0 < e["decode_steps"] <= e["decode_rows"] or e["step_ms"] <= 0 or
                any(not 0 <= b <= a for a, b in zip(spec["attempts"], spec["accepts"]))):
            raise ValueError("expected a depth-three speculative decode")
    fields = ("decode_steps", "decode_rows", "decode_tokens", "step_ms")
    steps, live, tokens, ms = [sum(e[key] for e in engines) for key in fields]
    attempts, accepts = [tuple(map(sum, zip(*(e["spec_decode"][key] for e in engines))))
                         for key in ("attempts", "accepts")]
    return (tokens * 1000 / ms, median(e["prefill_ms"] for e in engines) / 1000,
            ms / steps, tokens / live, steps, live, tokens, attempts, accepts)


def phases(path):
    return json.loads(path.read_text())["phases"]


def controls(roots, paths):
    """Compare matching cold workloads in consecutive boots, by concurrency."""
    sets = []
    for root in roots:
        groups = defaultdict(list)
        for path in paths:
            for p in phases(root / path):
                groups[p["concurrency"]].append(p)
        if not groups or (sets and groups.keys() != sets[0].keys()):
            raise ValueError("control concurrency mismatch")
        for c, group in groups.items():
            keys = [(p["class"], *signature(p)[3:]) for p in group]
            if sets and keys != [(p["class"], *signature(p)[3:]) for p in sets[0][c]]:
                raise ValueError("cold workload or reply mismatch")
        sets.append(groups)
    print("Build Clients Decode_tok/s Prefill_s Step_ms Tok/live Steps Live Committed Attempts Accepts")
    for c in sorted(sets[0]):
        for root, groups in zip(roots, sets):
            rate, cold, step, advance, *rest = summary(groups[c])
            print(root.name, c, f"{rate:.3f} {cold:.5f} {step:.4f} {advance:.4f}", *rest)


def same_scalar_work(left, right):
    """An identical final answer or number of steps alone cannot establish a pair."""
    a, x = left
    b, y = right
    return (a["concurrency"] == b["concurrency"] == 1 and signature(a) == signature(b)
            and a["engine"]["spec_decode"] == b["engine"]["spec_decode"] and x == y)


def timing_cost(ranks, start, steps):
    """Mean milliseconds per graph. Exchange intervals include any overlapping work."""
    totals = Counter()
    for rank in ranks:
        for i in range(start, start + steps):
            ts = rank[i][1]
            totals["Graph"] += ts[-1] - ts[0]
            totals["ModelExchanges"] += sum(ts[j+1] - ts[j] for j in range(1, 433, 2))
            totals["Verifier"] += ts[434] - ts[433]
            totals["Draft"] += ts[-1] - ts[434]
    return {key: ticks / (steps * len(ranks) * 1e6) for key, ticks in totals.items()}


def paired_savings(positions, control, treatment):
    """Weight each matched cursor once, regardless of how often it took each arm."""
    graph, attention = [], []
    # Include both exchanges and work leading into the low gather so moving
    # traffic from the attention product into the gather cannot look free.
    chain = ("LowQKV", "First", "LowGather", "Indexed", "Sliding", "AttnSum")
    for arms in positions:
        before, after = arms[control], arms[treatment]
        graph.append(mean(t["Graph"] for t in before) - mean(t["Graph"] for t in after))
        attention.append(mean(sum(t.get(k, 0) for k in chain) for t in before)
                         - mean(sum(t.get(k, 0) for k in chain) for t in after))
    return graph, attention


def report(root, reference, paths, replay, profiled=(), *, check_only=False):
    graphs, ranks = rank_data(root)
    names = {i: intervals(*layout) for i, layout in graphs.items()}
    steps = ranks[0]
    buckets, matched = defaultdict(list), defaultdict(lambda: defaultdict(list))
    observed, distribution = 0, Counter()
    runs, offsets = {}, {}
    if len(paths) != len(set(paths)) or not set(profiled) <= set(paths):
        raise ValueError("give each file once in launch order, including the profiled files")
    for path in paths:
        for p in phases(root / path):
            c = p["concurrency"]
            ref, = phases(reference / f"free{c}.json")
            if signature(p)[3:] != signature(ref)[3:]:
                raise ValueError("prompt or completion differs from the serving reference")
            summary([p])
            e = p["engine"]
            sequence = []
            cursor = e["prompt_tokens"]
            live, attempts, accepts = 0, [0] * 3, [0] * 3
            for offset in range(e["decode_steps"]):
                i = observed + offset
                (graph, arm, start, end), _ = steps[i]
                slots, rows, _ = graphs[graph]
                sequence.append((slots, rows, arm, start, end))
                if path not in profiled:
                    distribution[c, slots, rows] += 1
                if not replay and arm:
                    raise ValueError("unexpected replay arm")
                if slots > c:
                    raise ValueError("unexpected slot count")
                if c == 1:
                    if start != cursor:
                        raise ValueError("scalar position discontinuity")
                    cursor = end
                    for j in range(3):
                        attempts[j] += int(rows > j + 1)
                        accepts[j] += int(end - start > j + 1)
                live += slots
                if check_only or path in profiled:
                    continue
                # Subtract timestamps locally before averaging across GPUs.
                durations = [0.] * (2 * MESSAGES + 1)
                for rank in ranks:
                    t = rank[i][1]
                    for j in range(len(durations)):
                        durations[j] += (t[j+1] - t[j]) / 4e6
                values = defaultdict(float)
                for key, ms in zip(names[graph], durations):
                    values[key] += ms
                values["Target"] = sum(durations[:433])
                values["Draft"] = sum(durations[434:])
                values["Graph"] = sum(durations)
                if offset:
                    values["Between"] = mean(r[i][1][0] - r[i-1][1][-1] for r in ranks) / 1e6
                if arm == 0:
                    buckets[c, slots, rows].append(values)
                if c == 1 and rows > 1:
                    key = (p["requests"][0]["prompt_sha256"], rows, start, end)
                    matched[key][arm].append(values)
            if c == 1 and (attempts != e["spec_decode"]["attempts"] or
                           accepts != e["spec_decode"]["accepts"]):
                raise ValueError("depth or acceptance disagrees with the scalar cursor")
            if not e["decode_rows"] <= live:
                raise ValueError("more active requests than graph capacity")
            if (path in profiled or path == "free1.json") and c == 1:
                if path in runs:
                    raise ValueError("pairing expects a single scalar burst per file")
                runs[path] = p, sequence
                offsets[path] = observed
            observed += e["decode_steps"]
    if observed != len(steps):
        raise ValueError("extra steps outside the measured bursts")
    if check_only:
        return graphs, ranks
    for path in profiled:
        if path in runs:
            if "free1.json" not in runs or "free1.json" in profiled:
                raise ValueError("a profiled scalar burst needs an unprofiled free1.json")
            same = same_scalar_work(runs["free1.json"], runs[path])
            print("Scalar work matches free1.json including every row count and cursor", path, same)
            if same:
                n = len(runs[path][1])
                plain, pm = (timing_cost(ranks, offsets[f], n) for f in ("free1.json", path))
                print("Matched graph intervals in ms per step")
                print("Interval         Plain Profiled Difference")
                for key, value in plain.items():
                    print(f"{key:15} {value:6.3f} {pm[key]:8.3f} {pm[key]-value:+10.3f}")
    print("Trace steps", observed, "and unprofiled uses by (clients, slots, target rows)",
          sorted(distribution.items()))
    print("Original graph only, mean ms. Between excludes transitions across bursts.")
    for shape, cells in sorted(buckets.items()):
        keys = ("Graph", "Between", "Target", "Verifier", "Draft", *names_for_print(cells))
        print(shape, len(cells), *(f"{k}={mean(t[k] for t in cells if k in t):.4f}"
                                  for k in keys if any(k in t for t in cells)))
    if replay:
        labels = replay_arms(root, graphs)
        control = labels.index("Neither")
        print("Scalar matched positions. Positive saves time compared with neither change.")
        print("Attention includes low projections, gathers and attention reductions.")
        print("Rows Arm        Positions Mean_ms Median_ms Wins Attention_ms Rest_ms")
        for rows in (2, 3, 4):
            common = [arms for key, arms in matched.items() if key[1] == rows and len(arms) == 4]
            if not common:
                raise ValueError(f"no four-way overlap at {rows} rows")
            for arm in ((2, 1, 0) if labels == ATTENTION else (0, 3, 2)):
                delta, attention = paired_savings(common, control, arm)
                print(f"{rows:4} {labels[arm]:10} {len(delta):9} {mean(delta):7.3f}"
                      f" {median(delta):9.3f} {sum(d > 0 for d in delta):4}"
                      f" {mean(attention):12.3f} {mean(delta)-mean(attention):7.3f}")
    return graphs, ranks


def names_for_print(cells):
    return [k for k in cells[0] if k not in ("Graph", "Between", "Target", "Verifier", "Draft")]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, nargs="+")
    parser.add_argument("--reference", type=Path, help="release directory for a diagnostic trace")
    parser.add_argument("--replay", action="store_true", help="compare four scheduling arms")
    parser.add_argument("--check-hybrid", action="store_true", help="check scalar-only hybrid dispatch")
    parser.add_argument("--files", nargs="+", required=True, help="cold JSON filenames in run order")
    parser.add_argument("--profiled", nargs="+", default=[],
                        help="check these files but exclude their steps from timing")
    args = parser.parse_args()
    if args.reference:
        if len(args.log) != 1:
            parser.error("a trace requires exactly one log directory")
        graphs, _ = report(args.log[0], args.reference, args.files, args.replay, args.profiled)
        if args.check_hybrid:
            for rank in range(4):
                lines = last_session(args.log[0] / f"serve_r{rank}.log").splitlines()
                check_hybrid_counts(lines, rank, graphs)
            print("Checked scalar-only hybrid dispatch on", len(graphs), "graphs per rank")
    elif args.replay or args.profiled or args.check_hybrid:
        parser.error("--replay, --profiled and --check-hybrid require --reference")
    else:
        controls(args.log, args.files)
