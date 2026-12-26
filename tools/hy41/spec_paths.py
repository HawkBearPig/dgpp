#!/usr/bin/env python3
"""Compare whole greedy TP4 replies when two policies take different cursor paths."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from replay_report import last_session
from spec_counters import layout, unprofiled
from spec_policy import describe as describe_rates, match, paired_interval, report
from spec_report import intervals, phases, rank_data, same_scalar_work, signature


def window(ranks, offset, n):
    return [[rank[i] for i in range(offset, offset + n)] for rank in ranks]


def calibrated(root, ref):
    (reply, path), ranks = unprofiled(root, ref)
    # The unprofiled request follows the conditioning request.
    return (reply, path), window(ranks, len(path), len(path))


def sweep(root, long_only=False, *, hybrid=False):
    graphs, ranks = rank_data(root)
    if hybrid:
        from spec_staged import check_markers, hybrid_markers
        for rank in range(4):
            lines = last_session(root / f"serve_r{rank}.log").splitlines()
            if (check_markers(lines, rank, graphs) or not hybrid_markers(lines, rank, graphs)
                    or any(s.startswith("SPEC_STAGE_CLOCK ") for s in lines)):
                raise ValueError("expected the untimed hybrid projection control")
    offset = request = 0
    runs = []
    files = ("long.json",) if long_only else ("diverse.json", "long.json")
    for file in files:
        group = []
        for reply in phases(root / file):
            n = reply["engine"]["decode_steps"]
            if offset + n > len(ranks[0]):
                raise ValueError("incomplete sweep trace")
            steps = window(ranks, offset, n)
            path = []
            expected_arm = (0, 2, 2, 0)[request % 4] if hybrid else 0
            for (g, arm, a, b), _ in steps[0]:
                if arm != expected_arm or graphs[g][0] != 1:
                    raise ValueError("unexpected kernel or request count in scalar replay")
                path.append((graphs[g], a, b))
            spec = reply["engine"]["spec_decode"]
            if (spec["attempts"] != [sum(shape[1] > d for shape, _, _ in path) for d in (1, 2, 3)]
                    or spec["accepts"] != [sum(b-a > d for _, a, b in path) for d in (1, 2, 3)]):
                raise ValueError("trace disagrees with depth statistics")
            group.append(((reply, path), steps))
            request += 1
            offset += n
        runs.append(group)
    if offset != len(ranks[0]):
        raise ValueError("extra launches in sweep")
    return runs


def cumulative(run):
    """Prefix totals keyed by committed output offset, including the final partial step."""
    (reply, path), ranks = run
    e = reply["engine"]
    base = e["prompt_tokens"]
    budget = e["decode_tokens"]
    n = len(path)
    if (len(ranks) != 4 or n != e["decode_steps"] or budget <= 0 or
            budget + 1 != reply["requests"][0]["usage"]["completion_tokens"]):
        raise ValueError("inconsistent TP4 decode budget")
    result = {0: Counter()}
    cursor = 0
    for i, (shape, start, stop) in enumerate(path):
        rows = shape[1]
        if start != base + cursor or cursor >= budget or not 1 <= stop - start <= rows:
            raise ValueError("invalid speculative cursor")
        total = result[cursor].copy()
        total.update(Passes=1, Rows=rows)
        labels = layout(shape, False)
        for rank in ranks:
            ticks = list(rank[i][1])
            ticks.append(rank[i+1][1][0] if i+1 < n else ticks[-1])
            if len(ticks) != len(labels) + 1:
                raise ValueError("incomplete interval table")
            for key, a, b in zip(labels, ticks, ticks[1:]):
                if b < a:
                    raise ValueError("overlapping graphs")
                total[key] += b - a
                total["Total"] += b - a
        cursor = min(budget, stop - base)
        result[cursor] = total
    if cursor != budget:
        raise ValueError("unreconciled output count")
    return result


def segments(previous, candidate):
    # Decode rows and passes can differ. Only compare replies and committed counts.
    a, b = (signature(run[0][0]) for run in (previous, candidate))
    if a[1] != b[1] or a[3:] != b[3:]:
        raise ValueError("different committed work")
    old, new = map(cumulative, (previous, candidate))
    common = sorted(old.keys() & new.keys())
    for start, end in zip(common, common[1:]):
        yield start, end, old[end] - old[start], new[end] - new[start]


def describe(pairs, show_offsets=True):
    groups = defaultdict(list)
    for start, end, old, new in pairs:
        if old["Passes"] != new["Passes"]:
            key = "More passes" if new["Passes"] > old["Passes"] else "Fewer passes"
        elif old["Rows"] != new["Rows"]:
            key = "More rows" if new["Rows"] > old["Rows"] else "Fewer rows"
        else:
            key = "Same counts"
        groups[key].append((start, end, old, new))
        groups["All"].append((start, end, old, new))
    print("Total unprofiled ms per GPU over matched spans. Positive savings favor the candidate.")
    print("Group         Spans Passes old/new Rows old/new  Saved   Experts Exchanges   Draft   Other")
    for key in sorted(groups, key=lambda k: (k == "All", k)):
        group = groups[key]
        a, b = Counter(), Counter()
        for _, _, old, new in group:
            a.update(old)
            b.update(new)
        total, experts, exchange, draft = [(a[k] - b[k]) / 4e6 for k in
                                          ("Total", "Experts", "Exchange", "Draft")]
        print(f"{key:13} {len(group):5} {a['Passes']:6}/{b['Passes']:<6}"
              f" {a['Rows']:5}/{b['Rows']:<5} {total:7.2f} {experts:9.2f}"
              f" {exchange:9.2f} {draft:7.2f} {total-experts-exchange-draft:7.2f}")
        if show_offsets and key in ("More passes", "Fewer passes"):
            print("  Offsets", *(f"[{s},{t})" for s, t, _, _ in group))


def split_pairs(groups, markers):
    """Check the policy supplied to every decision, including the eager first draft."""
    offset = request = 0
    arms = [[], []]
    for group in groups:
        if len(group) % 2:
            raise ValueError("incomplete policy pair")
        for arm in arms:
            arm.append([])
        for run in group:
            policy = (0, 1, 1, 0)[request % 4]
            for _ in run[0][1]:
                if markers.get(offset) != (request, policy):
                    raise ValueError("missing or incorrect policy marker")
                offset += 1
            arms[policy][-1].append(run)
            request += 1
    if len(markers) != offset:
        raise ValueError("extra policy markers")
    return arms


def paired_sweep(root, long_only=False, *, hybrid=False, inspect_initial=False):
    reference = None
    for rank in range(4):
        markers = {}
        for line in last_session(root / f"serve_r{rank}.log").splitlines():
            if line.startswith("SPEC_POLICY "):
                owner, step, request, policy = map(int, line.split()[1:])
                if owner != rank or step in markers:
                    raise ValueError("wrong owner or duplicate policy marker")
                markers[step] = request, policy
        if not markers or (reference is not None and reference != markers):
            raise ValueError("ranks disagree on policy")
        reference = markers
    arms = split_pairs(sweep(root, long_only, hybrid=hybrid), reference)
    if hybrid and not inspect_initial:
        for left, right in zip(*arms, strict=True):
            for (a, _), (b, _) in zip(left, right, strict=True):
                if not same_scalar_work(a, b):
                    raise ValueError("hybrid projection changed the speculative path")
    return arms


def matched_projections(previous, candidate, *, long_only=False):
    """Account for a different initial width before either projection has executed."""
    left, right = [], []
    for long, (control, treatment) in enumerate(zip(previous, candidate, strict=True), int(long_only)):
        pairs = match([a[0][0] for a in control], [b[0][0] for b in treatment], long)
        left.append([])
        right.append([])
        for (key, _, _), a, b in zip(pairs, control, treatment, strict=True):
            if same_scalar_work(a[0], b[0]):
                left[-1].append(a)
                right[-1].append(b)
                continue
            (x, p), (y, q) = a[0], b[0]
            if (signature(x) != signature(y) or not p or not q or p[1:] != q[1:]
                    or p[0][1:] != q[0][1:] or p[0][0][1] == q[0][0][1]):
                raise ValueError(f"changed work beyond initial graph width at {key}")
            print("Initial width differs, retained in full decode comparison", key, p[0][0][1], q[0][0][1])
    return left, right


def projection_savings(previous, candidate):
    """Sum local clock differences only after comparing every position and depth."""
    names = ("Experts", "LatentSum", "FFNOutput", "OutGather")
    print("Hybrid projection savings in us per step, averaged over GPUs.")
    print("Rows  Steps    Engine  " + " ".join(f"{name:>10}" for name in names))
    edges, totals = {}, defaultdict(Counter)
    for control, treatment in zip(previous, candidate, strict=True):
        for (a, left), (b, right) in zip(control, treatment, strict=True):
            if not same_scalar_work(a, b):
                raise ValueError("cannot compare different projection paths")
            totals[0]["Engine"] += 1000*(a[0]["engine"]["step_ms"] - b[0]["engine"]["step_ms"])
            for i, (shape, _, _) in enumerate(a[1]):
                rows = shape[1]
                if rows not in edges:
                    labels = intervals(*shape)
                    edges[rows] = {k: [j for j, v in enumerate(labels) if v == k] for k in names}
                    if any(len(j) != 41 for j in edges[rows].values()):
                        raise ValueError("missing projection interval")
                totals[rows]["steps"] += 1
                for name, indices in edges[rows].items():
                    for x, y in zip(left, right, strict=True):
                        old, new = x[i][1], y[i][1]
                        totals[rows][name] += sum((old[j+1]-old[j]) - (new[j+1]-new[j])
                                                  for j in indices) / 4000
    for rows in sorted(totals, reverse=True):
        c = totals[rows]
        if rows:
            totals[0].update(c)
        n = c["steps"]
        rate = f"{c['Engine']/n:9.2f}" if not rows else " "*9
        print(f"{rows or 'All':>4} {n:6} {rate}", *(f"{c[k]/n:10.2f}" for k in names))


def pooled_rates(previous, candidate):
    pairs, identical = [], []
    for long, (control, treatment) in enumerate(zip(previous, candidate, strict=True)):
        group = match([a[0][0] for a in control], [b[0][0] for b in treatment], long)
        pairs.extend(group)
        identical.extend(pair for pair, a, b in zip(group, control, treatment, strict=True)
                         if same_scalar_work(a[0], b[0]))
    print("Policy   Decode_t/s  Cold_prefill_s  Step_ms  Steps Tokens Attempts Accepts Rejected")
    for label, subset in (("All hybrid replies", pairs), ("Matched paths only", identical)):
        if subset is identical and len(pairs) == len(identical):
            continue
        describe_rates(subset, label)
        interval = paired_interval(subset)
        if interval:
            print("Prompt resampling range", *(f"{v:+.3f}%" for v in interval))


def compare_sweeps(previous, candidate, focus=None, paired=False, long_only=False):
    found = False
    offset = 0
    for long, (old, new) in enumerate(zip(previous, candidate), start=int(long_only)):
        pairs = match([x[0][0] for x in old], [x[0][0] for x in new], long)
        print("Long sweep" if long else "Initial sweep")
        report(pairs)
        if paired:
            by_order = defaultdict(list)
            for i, pair in enumerate(pairs, start=offset):
                by_order[pair[0][2], i % 2].append(pair)
            for (limit, first), group in sorted(by_order.items()):
                label = ("previous", "candidate")[first]
                describe_rates(group, f"Order check, {limit} tokens, {label} first")
            offset += len(pairs)
        groups = defaultdict(list)
        for (case, _, _), a, b in zip(pairs, old, new):
            name, index, budget = case
            intervals = list(segments(a, b))
            groups[budget, name].extend(intervals)
            groups[budget, "all"].extend(intervals)
            if focus == f"{name}/{index}/{budget}":
                found = True
                print(f"Focus {focus}")
                describe(intervals)
        for (budget, name), rows in sorted(groups.items()):
            print(f"Budget {budget}, {name}")
            describe(rows, show_offsets=False)
    if focus and not found:
        raise ValueError("focus not present in sweep")


def counterbalance(first, repeat):
    """Match each prompt across both orders, keeping the two measurements together."""
    if len(first[0][0]) % 2 != 1:
        raise ValueError("the two long sweeps must start with opposite policies")
    a, b = ([r[0][0] for r in arm[-1]] for arm in first)
    c, d = ([r[0][0] for r in arm[-1]] for arm in repeat)
    match(a, c, True)
    match(b, d, True)
    return match(a, b, True) + match(c, d, True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("candidate", type=Path, nargs="?")
    parser.add_argument("reference", type=Path, nargs="?", help="cold release reply JSON")
    parser.add_argument("--sweep", action="store_true", help="use diverse.json then long.json in each trace")
    parser.add_argument("--paired", action="store_true", help="use one hy41_spec_pair world")
    parser.add_argument("--hybrid", action="store_true", help="check hy41_spec_hybrid_pair instead")
    parser.add_argument("--inspect-initial", action="store_true",
                        help="separate first-width changes in hybrid sweeps, retaining every reply")
    parser.add_argument("--repeat-long", type=Path, help="fresh paired world with just the long sweep")
    parser.add_argument("--focus", help="show offsets of a sweep case, e.g. code/0/256")
    args = parser.parse_args()
    if args.inspect_initial and (not args.hybrid or args.repeat_long):
        parser.error("--inspect-initial requires a single --hybrid sweep")
    if args.paired or args.hybrid:
        if args.candidate or args.sweep:
            parser.error("--paired takes a single world directory")
        first = paired_sweep(args.previous, hybrid=args.hybrid, inspect_initial=args.inspect_initial)
        if args.hybrid:
            exact = matched_projections(*first) if args.inspect_initial else first
            print("Matched paths", sum(map(len, exact[0])), "of", sum(map(len, first[0])))
            projection_savings(*exact)
            pooled_rates(*first)
            if args.inspect_initial:
                print("Every reply follows, including any initial width differences.")
        compare_sweeps(*first, focus=args.focus, paired=True)
        if args.repeat_long:
            repeat = paired_sweep(args.repeat_long, long_only=True, hybrid=args.hybrid)
            print("Reversed order")
            compare_sweeps(*repeat, paired=True, long_only=True)
            print("Both orders, long sweep")
            report(counterbalance(first, repeat))
    elif (args.repeat_long or not args.candidate or args.sweep == bool(args.reference)
          or (args.focus and not args.sweep)):
        parser.error("supply both worlds with either a release reference or --sweep")
    elif args.sweep:
        compare_sweeps(sweep(args.previous), sweep(args.candidate), args.focus)
    else:
        ref, = phases(args.reference)
        describe(segments(calibrated(args.previous, ref), calibrated(args.candidate, ref)))
