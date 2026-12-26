#!/usr/bin/env python3
"""Compare pre-decode during the latent reduction with and without its two readers."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from replay_report import last_session
from spec_repeats import step_ns
from spec_report import intervals, phases, report, same_scalar_work

ORDER = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
ARMS = [0, 0] + [arm for sweep in ORDER for arm in sweep]
NAMES = ("Original", "NoReaders", "Staged", "StagedNoReaders")
WAIT_NAMES = ("Original", "OriginalLate", "Staged", "StagedLate")
PAD_NAMES = ("Original", "OriginalLate", "Padded", "PaddedLate")
WINDOW = ("Experts", "LatentSum", "FFNOutput", "OutGather")


def check_markers(lines, rank, graphs):
    expected = {(rank, g, rows, 41, 82) for g, (slots, rows, _) in graphs.items() if slots == 1}
    actual = [tuple(map(int, line.split()[1:])) for line in lines if line.startswith("SPEC_STAGED ")]
    if not expected or set(actual) != expected or len(actual) != len(expected):
        raise ValueError("incomplete staged output replay")
    wait = [tuple(map(int, line.split()[1:])) for line in lines if line.startswith("SPEC_STAGE_WAIT ")]
    if wait and (set(wait) != {e[:2] for e in expected} or len(wait) != len(expected)):
        raise ValueError("incomplete late-launch replay")
    return bool(wait)


def hybrid_markers(lines, rank, graphs):
    expected = {(rank, g) for g, (slots, _, _) in graphs.items() if slots == 1}
    markers = [tuple(map(int, s.split()[1:])) for s in lines if s.startswith("SPEC_STAGE_HYBRID ")]
    if markers and (set(markers) != expected or len(markers) != len(expected)):
        raise ValueError("incomplete register staging replay")
    return bool(markers)


def pad_markers(lines, rank, graphs):
    expected = {(g, a) for g, (slots, _, _) in graphs.items() if slots == 1 for a in range(4)}
    records = {}
    for line in lines:
        if not line.startswith("SPEC_STAGE_PAD "):
            continue
        r, g, rows, arm, regs, static, extra, limit, target, goal = map(int, line.split()[1:])
        if (r != rank or (g, arm) not in expected or graphs[g][1] != rows or (g, arm) in records or
                min(regs, static, limit, goal) <= 0 or target - static != 48 * 1024 - 128 or
                extra != (target - static if arm & 2 else 0) or
                not (limit == goal if arm & 2 else limit > goal)):
            raise ValueError("invalid clocked padding control")
        records[g, arm] = (regs, static, extra, limit, target, goal)
    if not records:
        return None
    if records.keys() != expected:
        raise ValueError("incomplete clocked padding control")
    base = next(v for (_, a), v in records.items() if a == 0)
    padded = next(v for (_, a), v in records.items() if a == 2)
    if (base[:2] != padded[:2] or base[4:] != padded[4:] or
            any(v != (padded if a & 2 else base) for (_, a), v in records.items())):
        raise ValueError("padding changed kernel resources or varied by graph")
    return base, padded


def read_clock(lines, rank, graphs, steps):
    """Each row sums the sampled block leaders in each of the 41 output grids."""
    expected = {(rank, g) for g, (slots, _, _) in graphs.items() if slots == 1}
    headers = [tuple(map(int, s.split()[1:])) for s in lines if s.startswith("SPEC_STAGE_CLOCK ")]
    samples = {}
    widths = set()
    for line in lines:
        if not line.startswith("SPEC_STAGE_TIME "):
            continue
        owner, i, arm, n, pre, wait, post, hidden, start, end, ready = map(int, line.split()[1:])
        if (owner != rank or i in samples or i not in steps or steps[i][0][1] != arm or
                n not in (41 * 8, 41 * 96) or min(pre, wait, post) < 0 or not 0 <= hidden <= pre or
                end - start != pre + wait + post or not 0 <= ready <= n):
            raise ValueError("invalid output phase timestamps")
        samples[i] = tuple(v / (n * 1000) for v in (start, pre, hidden, wait, post, end)) + (100*ready/n,)
        widths.add(n)
    if not headers and not samples:
        return None
    if (set(headers) != expected or len(headers) != len(expected) or len(widths) != 1 or
            samples.keys() != steps.keys()):
        raise ValueError("missing staged phase observations")
    return samples


def read_tail(lines, rank, steps, clocks):
    """Keep every phase of the latest sampled block in each layer together."""
    samples = {}
    for line in lines:
        if not line.startswith("SPEC_STAGE_TAIL "):
            continue
        owner, i, arm, n, lo, hi, latest, start, pre, hidden, wait, post, end, ready = map(
            int, line.split()[1:])
        if (not clocks or owner != rank or i in samples or i not in steps or steps[i][0][1] != arm or
                n != 41 or not lo <= start <= hi <= latest <= end or start + pre > latest or
                min(pre, wait, post) < 0 or not 0 <= hidden <= pre or not 0 <= ready <= n or
                end - start != pre + wait + post):
            raise ValueError("invalid sampled tail observations")
        cols = (lo, hi, latest, start, pre, hidden, wait, post, end)
        values = tuple(v / (n * 1000) for v in cols)
        if not (values[0] <= clocks[i][0] <= values[1] and clocks[i][5] <= values[8]):
            raise ValueError("sampled tail contradicts block means")
        samples[i] = values + (100*ready/n,)
    if samples and samples.keys() != steps.keys():
        raise ValueError("incomplete sampled tail observations")
    return samples or None


def read_blocks(lines, rank, steps, n, clocks, tail):
    """Cross-check summaries indexed by CTA against independent per-call totals."""
    expected = Counter()
    totals = Counter()
    for i, ((g, arm, _, _), _) in steps.items():
        if i >= 2*n and 1 <= i % n < n-2:
            expected[g, arm] += 41
            if clocks:
                for j in (0, 1, 3, 4, 5, 6):
                    factor = 1000 if j != 6 else .01
                    totals[g, arm, j] += round(clocks[i][j] * (41 * 96) * factor)
    data = {}
    width = None
    for line in lines:
        if line.startswith("SPEC_STAGE_TIME "):
            width = int(line.split()[4]) // 41
        if not line.startswith("SPEC_STAGE_BLOCK "):
            continue
        r, g, arm, j, count, start, pre, wait, post, end, ready, last, tied = map(int, line.split()[1:])
        if (r != rank or (g, arm, j) in data or not 0 <= j < 96 or count <= 0 or
                count != expected[g, arm] or min(pre, wait, post) < 0 or
                end - start != pre + wait + post or not 0 <= ready <= count or
                not 0 <= last <= tied <= count):
            raise ValueError("invalid per-block clock report")
        data[g, arm, j] = count, start, pre, wait, post, end, ready, last, tied
    if width != 96 and not data:
        return None
    if width != 96 or not tail or not clocks or len(data) != len(expected) * 96:
        raise ValueError("incomplete full-grid observation")
    for (g, arm), count in expected.items():
        row = [sum(v) for v in zip(*(data[g, arm, j] for j in range(96)))]
        if row[7] != count or row[1:7] != [totals[g, arm, j] for j in (0, 1, 3, 4, 5, 6)]:
            raise ValueError("block totals disagree with step clocks")
    return data


def describe_blocks(blocks, names):
    print("Interior CTA means by block index in us. Last% gives the share of latest finishes",
          "using the smallest index on ties. AtMax counts block leaders at the maximum per grid.")
    print("Arm             Blocks   Entry     Pre    Wait    Post    Exit  Ready%   Last%   AtMax")
    for arm, name in enumerate(names):
        rows = [(j, values) for rank in blocks for (_, a, j), values in rank.items() if a == arm]
        grids = sum(v[7] for _, v in rows)
        for label, ids in [("old-8", range(0, 96, 12))] + [
                (f"{start}-{start+23}", range(start, start+24)) for start in range(0, 96, 24)]:
            sums = [sum(v) for v in zip(*(values for j, values in rows if j in ids))]
            fields = [v / sums[0] / 1000 for v in sums[1:6]]
            fields.extend((100*sums[6]/sums[0], 100*sums[7]/grids, sums[8]/grids))
            print(f"{name:15} {label:5}", *(f"{value:7.3f}" for value in fields))


def describe_finish(path, ranks, tails, names):
    """Decompose the rank-local sum-done to output-gather-entry interval."""
    n = len(path)
    values = defaultdict(list)
    for k in range(1, n-2):
        edges = [j for j, label in enumerate(intervals(*path[k][0])) if label == "FFNOutput"]
        if len(edges) != 41:
            raise ValueError("unexpected output projection layout")
        for b, arm in enumerate(ARMS[2:], start=2):
            i = b*n+k
            for rank, tail in zip(ranks, tails):
                ticks = rank[i][1]
                duration = sum(ticks[j+1] - ticks[j] for j in edges) / 41000
                _, _, _, start, pre, _, wait, post, end, _ = tail[i]
                values[arm].append((start, pre, wait, post, duration-end, duration))
    print("Mean us per layer from latent sum done to output gather entry. Signed entry, pre,",
          "wait, post and residual sum to FFNOutput. Residual includes unsampled warp completion,",
          "clock writes, grid retirement and gather scheduling.")
    print("Arm               Entry      Pre     Wait     Post Residual FFNOutput")
    means = [list(map(mean, zip(*values[a]))) for a in range(4)]
    for name, cols in zip(names, means):
        print(f"{name:15}", *(f"{v:8.3f}" for v in cols))
    print(f"{names[2]+'–Original':15}", *(f"{b-a:+8.3f}" for a, b in zip(means[0], means[2])))
    return means


def describe_clock(path, samples, names=WAIT_NAMES, *, tail=False):
    """Use the same interior positions as the uninstrumented whole-step control."""
    n = len(path)
    data = defaultdict(list)
    for b, arm in enumerate(ARMS[2:], start=2):
        for i in range(1, n - 2):
            for rank in samples:
                values = rank[b * n + i]
                data["all", arm].append(values)
                data[path[i][0][1], arm].append(values)
    if tail:
        print("Latest sampled finishers by layer. First/last entry and last arrival at the wait",
              "can belong to other blocks. The other columns refer to the same finisher.")
    print("Block leader means in us. Entry and exit relative to the sampled rank's sum done.",
          "Hidden is the part of pre before sum done. Ready is the percentage reaching wait",
          "by sum done. These instrumented block means do not measure the grid critical path.")
    extra = "FirstIn  LastIn LastPre " if tail else ""
    print(f"Rows Arm            {extra}   Entry     Pre  Hidden    Wait    Post    Exit  Ready%")
    for rows in ["all", *sorted({shape[1] for shape, _, _ in path[1:-2]})]:
        by_arm = []
        for arm, name in enumerate(names):
            cols = list(map(mean, zip(*data[rows, arm])))
            by_arm.append(cols)
            print(f"{rows!s:4} {name:14}", *(f"{v:7.3f}" for v in cols))
        delta = [b - a for a, b in zip(by_arm[0], by_arm[2])]
        print(f"{rows!s:4} {names[2]+'–Original':14}", *(f"{v:+7.3f}" for v in delta))


def check_schedule(graphs, steps, replies):
    n = replies[0]["engine"]["decode_steps"] if replies else 0
    if (not 25 <= n <= 99 or len(replies) != len(ARMS) or len(steps) != n * len(ARMS) or
            any(p["engine"]["decode_steps"] != n or p["concurrency"] != 1 for p in replies)):
        raise ValueError("need two controls and four sweeps of four complete scalar replies")
    reference = None
    for b, expected in enumerate(ARMS):
        path = []
        for i in range(b * n, (b + 1) * n):
            (g, arm, start, end), _ = steps[i]
            if graphs[g][0] != 1 or arm != expected:
                raise ValueError("arm assignment changed within or across replies")
            path.append((graphs[g], start, end))
        if b == 1:
            reference = replies[b], path
        if b > 1 and not same_scalar_work(reference, (replies[b], path)):
            raise ValueError("measured reply changed the speculative path")
    return reference[1]


def complete_ms(ranks, b, n):
    # Include all edges and gaps within the reply, never the next prefill.
    return mean(rank[(b + 1) * n - 1][1][-1] - rank[b * n][1][0] for rank in ranks) / 1e6


def pairs(path, ranks):
    """Pair equal positions inside each sweep. All deltas use one rank's clock."""
    n = len(path)
    for k in range(1, n - 2):
        shape, _, _ = path[k]
        labels = intervals(*shape)
        edges = [[i for i, name in enumerate(labels) if name == key] for key in WINDOW]
        if any(len(v) != 41 for v in edges):
            raise ValueError("unexpected target projection layout")
        for sweep, order in enumerate(ORDER):
            group = {}
            for j, arm in enumerate(order):
                i = (2 + sweep * 4 + j) * n + k
                ticks = [rank[i][1] for rank in ranks]
                stages = [mean(sum(t[e + 1] - t[e] for e in v) for t in ticks) / 1e6 for v in edges]
                group[arm] = [step_ns(ranks, i) / 1e6, *stages]
            yield shape[1], sweep, group


def describe(path, ranks, replies, wait=False, names=None):
    data = list(pairs(path, ranks))
    if names is None:
        names = WAIT_NAMES if wait else NAMES
    print("Mean ms per step. Engine and full GPU time cover every step. Last five columns use",
          "interior steps only.")
    print("Arm              Engine  FullGPU Interior Experts LatentSum FFNOutput OutGather")
    for arm, name in enumerate(names):
        bursts = [b for b in range(2, len(ARMS)) if ARMS[b] == arm]
        engine = mean(replies[b]["engine"]["step_ms"] for b in bursts) / len(path)
        full = mean(complete_ms(ranks, b, len(path)) for b in bursts) / len(path)
        cols = [mean(group[arm][j] for _, _, group in data) for j in range(1 + len(WINDOW))]
        print(f"{name:15}", *(f"{x:7.4f}" for x in (engine, full, *cols)))
    print("Interior step ms saved over Original by sweep")
    for arm, name in enumerate(names[1:], start=1):
        sweeps = [mean(g[0][0] - g[arm][0] for _, s, g in data if s == sweep) for sweep in range(4)]
        print(f"{name:15}", *(f"{x:+8.4f}" for x in sweeps))
    strata = defaultdict(list)
    for rows, _, group in data:
        strata[rows].append(group)
    print("Rows Pairs Arm               Step mean   Median  LatentSum+FFNOutput  Step wins")
    for rows, groups in [("all", [g for _, _, g in data]), *sorted(strata.items())]:
        for arm, name in enumerate(names[1:], start=1):
            whole = [g[0][0] - g[arm][0] for g in groups]
            local = mean(sum(g[0][2:4]) - sum(g[arm][2:4]) for g in groups)
            print(f"{rows!s:4} {len(groups):5} {name:15} {mean(whole):+11.4f}",
                  f"{median(whole):+8.4f} {local:+20.4f} {sum(v > 0 for v in whole):10}")
    if wait:
        print("Positive values are ms saved. Local covers LatentSum and FFNOutput.")
        print("Change                       Step      Local   Step by sweep")
        for label, before, after in (("Original early launch", 1, 0), (names[2]+" early launch", 3, 2),
                                     (names[2]+" when late", 1, 3), (names[2]+" when early", 0, 2)):
            whole = [g[before][0] - g[after][0] for _, _, g in data]
            local = [sum(g[before][2:4]) - sum(g[after][2:4]) for _, _, g in data]
            sweeps = [mean(v for v, (_, s, _) in zip(whole, data) if s == i) for i in range(4)]
            print(f"{label:24} {mean(whole):+8.4f} {mean(local):+9.4f}",
                  *(f"{v:+8.4f}" for v in sweeps))


def analyze(root, reference):
    graphs, ranks = report(root, reference, ["series.json"], True, check_only=True)
    logs = [last_session(root / f"serve_r{r}.log").splitlines() for r in range(4)]
    modes = {check_markers(logs[r], r, graphs) for r in range(4)}
    variants = {hybrid_markers(logs[r], r, graphs) for r in range(4)}
    padding = {pad_markers(logs[r], r, graphs) for r in range(4)}
    if len(modes) != 1 or len(variants) != 1 or len(padding) != 1:
        raise ValueError("inconsistent staged launch experiment")
    replies = phases(root / "series.json")
    path = check_schedule(graphs, ranks[0], replies)
    print(f"Matched {len(replies)} replies of {len(path)} steps on four ranks")
    wait = modes.pop()
    names = WAIT_NAMES if wait else NAMES
    hybrid = variants.pop()
    if hybrid:
        names = tuple(name.replace("Staged", "Hybrid") for name in names)
    clocks = [read_clock(logs[r], r, graphs, ranks[r]) for r in range(4)]
    tails = [read_tail(logs[r], r, ranks[r], clocks[r]) for r in range(4)]
    blocks = [read_blocks(logs[r], r, ranks[r], len(path), clocks[r], tails[r]) for r in range(4)]
    controls = padding.pop()
    if controls:
        if hybrid or not wait or not all(blocks):
            raise ValueError("padding requires full original-kernel clock coverage")
        names = PAD_NAMES
        print("Arm       Registers Static_B Dynamic_B Blocks/SM Staged_B Staged_blocks/SM")
        for label, record in zip((names[0], names[2]), controls):
            print(label, *record)
    if any(clocks):
        if not wait or not all(clocks):
            raise ValueError("inconsistent device phase experiment")
        describe_clock(path, clocks, names)
    if any(tails):
        if not all(tails):
            raise ValueError("inconsistent sampled tail experiment")
        describe_clock(path, tails, names, tail=True)
        means = describe_finish(path, ranks, tails, names)
    if any(blocks):
        if not all(blocks):
            raise ValueError("inconsistent full-grid experiment")
        describe_blocks(blocks, names)
    describe(path, ranks, replies, wait, names)
    if all(blocks):
        return names[2], means, blocks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--timeline", type=Path, help="write a standalone HTML timeline for full clocks")
    args = parser.parse_args()
    results = [analyze(root, args.reference) for root in args.roots]
    if args.timeline:
        from spec_finish import render
        if not all(results):
            parser.error("the timeline needs all 96 clocks in every run")
        args.timeline.write_text(render(results), encoding="utf-8")


if __name__ == "__main__":
    main()
