#!/usr/bin/env python3
"""Compare exchange-triggered weight reads and compact TP4 gathers.

Use a full scalar calendar rotation of 18 cold replies in series.json.
For optional counter attribution, set DGPP_HY41_TRACE_STEPS to the reply
length and sample all four ranks over complete final sweeps.
"""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import NamedTuple

from replay_report import last_session
from spec_calendar import describe, read_misses
from spec_report import MESSAGES, check_hybrid_counts, intervals, phases, report
from spec_staged import ARMS, ORDER, check_schedule, complete_ms

NAMES = ("Original", "Compact", "Producer", "Combined")
WINDOWS = 176


class Plan(NamedTuple):
    rows: int
    lead: int
    size: int
    windows: tuple


def parse(lines, rank, graphs, steps):
    meta, windows, samples = {}, {}, {}
    for line in lines:
        if not line.startswith(("SPEC_WAVE ", "WAVE_PLAN ", "WAVE_STEP ")):
            continue
        tag, *fields = line.split()
        owner, index, *values = map(int, fields)
        if owner != rank:
            raise ValueError("wrong producer rank")
        if tag == "SPEC_WAVE":
            rows, gathers, ranges, count, size, lead = values
            if (index in meta or index not in graphs or graphs[index][:2] != (1, rows) or
                    rows not in range(1, 5) or gathers != 137 or count != WINDOWS or
                    ranges != (300 if rows >= 3 else 382) or size <= 0 or lead not in (0, 1)):
                raise ValueError("invalid or duplicate producer shape")
            meta[index] = rows, lead, size
            continue
        if tag == "WAVE_STEP":
            arm, *values = values
            if (index not in steps or arm not in (2, 3) or steps[index][0][1] != arm):
                raise ValueError("producer timestamp on the wrong step or arm")
            records = samples
        else:
            records = windows
        if index in records or len(values) != 2*WINDOWS:
            raise ValueError("duplicate or incomplete producer record")
        records[index] = tuple(zip(values[::2], values[1::2]))
    expected = {g for g, shape in graphs.items() if shape[0] == 1}
    if (not expected or set(meta) != expected or set(windows) != expected or
            set(samples) != {i for i, (key, _) in steps.items() if key[1] >= 2}):
        raise ValueError("missing or unexpected producer shape, plan or timestamps")
    plans = {}
    for g, (rows, lead, size) in meta.items():
        groups = windows[g]
        if (any(r < 0 or r > MESSAGES or n <= 0 or n % 16 for r, n in groups) or
                any(a[0] > b[0] for a, b in zip(groups, groups[1:])) or
                sum(n for _, n in groups) != size):
            raise ValueError("invalid producer triggers or byte total")
        plans[g] = Plan(rows, lead, size, groups)
    if len({p.lead for p in plans.values()}) != 1:
        raise ValueError("inconsistent producer lead across captures")
    for i, envelopes in samples.items():
        (g, *_), ticks = steps[i]
        first0 = last0 = ticks[0]
        # Every worker visits every group in order. Their envelopes can
        # overlap, but neither the first nor last worker can go backwards.
        for (ready, _), (first, last) in zip(plans[g].windows, envelopes):
            trigger = ticks[2*ready-1] if ready else ticks[0]
            if not (trigger <= first < last <= ticks[-1] and first0 <= first and last0 <= last):
                raise ValueError("unordered worker envelopes or timestamp outside trigger/graph")
            first0, last0 = first, last
    return plans, samples


@dataclass
class Placement:
    groups: int = 0
    volume: int = 0
    entry: int = 0
    triggered: int = 0
    by_done: int = 0
    next_count: int = 0
    next_volume: int = 0
    by_next: int = 0
    late: int = 0
    late_count: int = 0
    max_late: int = 0
    delay: int = 0

    def add(self, ticks, ready, size, first, last):
        self.groups += 1
        self.volume += size
        if not ready:
            self.entry += size
            return
        self.triggered += 1
        self.delay += first-ticks[2*ready-1]
        if last <= ticks[2*ready]:
            self.by_done += size
        # The final exchange has an end but no successor in this graph.
        if ready < MESSAGES:
            next_entry = ticks[2*ready+1]
            self.next_count += 1
            self.next_volume += size
            if last <= next_entry:
                self.by_next += size
            elif first > next_entry:
                self.late += size
                self.late_count += 1
                self.max_late = max(self.max_late, first-next_entry)


def placements(plans, graphs, ranks, samples):
    labels = {g: intervals(*graphs[g]) for g in plans}
    totals, phases = defaultdict(Placement), defaultdict(Placement)
    counts = Counter()
    for rank, records in zip(ranks, samples, strict=True):
        for i, envelope in records.items():
            (g, arm, *_), ticks = rank[i]
            counts[arm] += 1
            for (ready, size), (first, last) in zip(plans[g].windows, envelope, strict=True):
                totals[arm].add(ticks, ready, size, first, last)
                if ready:
                    phases[arm, labels[g][2*ready-1]].add(ticks, ready, size, first, last)
    if set(counts) != {2, 3} or counts[2] != counts[3]:
        raise ValueError("unpaired producer arms")
    return counts, totals, phases


def describe_placement(counts, totals, by_trigger, names=NAMES):
    print("Producer window envelopes on all steps. MB per GPU per step. Entry groups have no",
          "triggering exchange. Next comparisons omit entry and the last exchange.")
    print("Arm        Groups  TotalMB EntryMB TriggerMB ByEndMB NextEligibleMB ByNextMB",
          "LateMB LateGroups MaxLate_us")
    for arm in (2, 3):
        v = totals[arm]
        n = counts[arm]
        print(f"{names[arm]:10} {v.groups/n:6.1f}",
              *(f"{x/n/1e6:8.3f}" for x in (v.volume, v.entry, v.volume-v.entry,
                                           v.by_done, v.next_volume, v.by_next, v.late)),
              f"{v.late_count/n:9.3f} {v.max_late/1000:10.3f}")
    print("ByEnd and ByNext count entire windows completed by trigger end or next exchange entry.",
          "Late means the first worker started after next entry. Volumes are planned reads.",
          "First_us is the mean first-worker delay after trigger entry.",
          "MaxLate_us is the largest delay past next entry.")
    print("Arm        Trigger        MB/step    ByEnd   ByNext     Late    LateMB/step",
          "Late groups  First_us MaxLate_us")

    def pct(x, total):
        return f"{x/total:7.2%}" if total else "      -"

    for (arm, name), v in sorted(by_trigger.items(), key=lambda kv: (kv[0][0], -kv[1].late, kv[0][1])):
        print(f"{names[arm]:10} {name:13} {v.volume/counts[arm]/1e6:9.3f}",
              pct(v.by_done, v.volume), pct(v.by_next, v.next_volume),
              pct(v.late, v.next_volume), f"{v.late/counts[arm]/1e6:12.3f}",
              f"{v.late_count:6}/{v.next_count:<6}",
              f"{v.delay/v.triggered/1000:8.3f} {v.max_late/1000:10.3f}")


EFFECTS = ("Producer", "Producer on Compact", "Compact", "Compact on Producer",
           "Combined", "Interaction")


def effects(cost):
    original, compact, producer, combined = (cost[a] for a in range(4))
    reader = original-producer
    with_compact = compact-combined
    return (reader, with_compact, original-compact, producer-combined, original-combined,
            with_compact-reader)


def paired(values):
    """Compute signed effects inside each measured, complete four-arm sweep."""
    if not values or not set(values) <= set(range(2, len(ARMS))):
        raise ValueError("expected measured replies without conditioning")
    result = []
    for sweep, order in enumerate(ORDER):
        first = 2+4*sweep
        cell = {a: values[first+j] for j, a in enumerate(order) if first+j in values}
        if cell:
            if len(cell) != 4:
                raise ValueError("incomplete factorial sweep")
            result.append(effects(cell))
    return list(zip(*result))


def describe_effects(replies, ranks, n):
    engine, full, interior = {}, {}, {}
    for b in range(2, len(ARMS)):
        engine[b] = replies[b]["engine"]["step_ms"]/n
        full[b] = complete_ms(ranks, b, n)/n
        lo, hi = b*n+1, (b+1)*n-2
        interior[b] = mean(r[hi][1][0]-r[lo][1][0] for r in ranks)/(n-3)/1e6
    print("Matched savings in ms/step. Positive interaction means combining the changes",
          "saves more than the sum of the two separate changes.")
    print("Effect                 Engine   FullGPU Interior  Interior by sweep")
    for name, e, f, inner in zip(EFFECTS, paired(engine), paired(full), paired(interior)):
        print(f"{name:21} {mean(e):+8.4f} {mean(f):+8.4f} {mean(inner):+8.4f}",
              *(f"{v:+8.4f}" for v in inner))


def describe_counters(samples, names=NAMES):
    print("Profiled L2 read-miss MB per GPU per step, including unrelated activity.")
    print("Arm          Full  Interior")
    for a, name in enumerate(names):
        full, inner, *_ = map(mean, zip(*(v for b, v in samples.items() if ARMS[b] == a)))
        print(f"{name:10} {full/1e6:8.2f} {inner/1e6:8.2f}")
    if names != NAMES:
        return
    print("Positive values mean fewer read misses. Interior endpoints shifted ±5 us.")
    print("Effect                 Full   Interior    -5 us    +5 us   Interior by sweep")
    cols = [paired({b: v[j]/1e6 for b, v in samples.items()}) for j in range(4)]
    for name, full, inner, minus, plus in zip(EFFECTS, *cols):
        print(f"{name:21}", *(f"{mean(t):+8.2f}" for t in (full, inner, minus, plus)),
              *(f"{v:+8.2f}" for v in inner))


def use_bins(logs, plans):
    maps = []
    for r, lines in enumerate(logs):
        uses = {}
        for line in lines:
            if not line.startswith("WAVE_USE "):
                continue
            owner, g, *bins = map(int, line.split()[1:])
            if (owner != r or g in uses or g not in plans or len(bins) != WINDOWS
                    or min(bins) < 0 or max(bins) > MESSAGES):
                raise ValueError("invalid matrix use bins")
            uses[g] = bins
        if uses and uses.keys() != plans.keys():
            raise ValueError("incomplete matrix use bins")
        if maps and uses != maps[-1]:
            raise ValueError("different matrix uses across ranks")
        maps.append(uses)
    if not maps[0] and any(p.lead for p in plans.values()):
        raise ValueError("missing use data for consumer release")
    return maps[0]


def check_use(plans, ranks, samples, uses, names=NAMES):
    """Compare each reader envelope with the interval of the first matching product."""
    counts = Counter()
    table = defaultdict(Counter)
    for rank, windows in zip(ranks, samples, strict=True):
        for i, groups in windows.items():
            (g, arm, *_), ts = rank[i]
            counts[arm] += 1
            for (trigger, size), (first, last), m in zip(plans[g].windows, groups, uses[g], strict=True):
                key = table[arm]
                key["payload"] += size
                if trigger > m:
                    if plans[g].lead:
                        raise ValueError("trigger follows first product interval")
                    key["scheduled_late"] += size
                if first >= ts[2*m+1]:
                    key["late"] += size
                if last <= ts[2*m]:
                    key["early"] += size
                if last <= ts[2*m+1]:
                    key["done"] += size
    print("By address. MB/step in whole groups. The first product can occur anywhere",
          "within its work interval. Completion by interval end does not imply a cache hit.")
    print("Arm            MB  TriggerAfter  StartAfter  DoneBefore  DoneByEnd")
    for arm, row in sorted(table.items()):
        print(f"{names[arm]:10}", *(f"{row[k]/counts[arm]/1e6:10.3f}" for k in
                                    ("payload", "scheduled_late", "late", "early", "done")))


def validate_advance(logs, graphs, plans, uses):
    """Require the exact 37 post-expert ranges, with the same consumer bins."""
    advanced = None
    for r, lines in enumerate(logs):
        sizes = {}
        for line in lines:
            if not line.startswith("WAVE_ADVANCE "):
                continue
            owner, g, count, size = map(int, line.split()[1:])
            if owner != r or g in sizes or g not in plans or (count, size) != (37, 455172096):
                raise ValueError("invalid scheduled advance")
            sizes[g] = size
        if sizes and sizes.keys() != plans.keys():
            raise ValueError("missing scheduled advance")
        if advanced is not None and advanced != sizes:
            raise ValueError("different advances on different ranks")
        advanced = sizes
    for g, p in plans.items():
        labels = intervals(*graphs[g])
        moved = []
        for i, ((start, size), due) in enumerate(zip(p.windows, uses[g], strict=True)):
            if start == due:
                continue
            if (not i or start != due-1 or start != p.windows[i-1][0] or
                    labels[2*start-1] != "LatentSum" or labels[2*due-1] != "OutGather" or
                    size + p.windows[i-1][1] > 18*1024**2):
                raise ValueError("unexpected early group")
            moved.append(size)
        if (len(moved), sum(moved)) != ((37, advanced[g]) if advanced else (0, 0)):
            raise ValueError("early group volume differs from plan")
    return bool(advanced)


def segment_controls(logs, graphs, plans, ranks, samples):
    counts = Counter()
    totals = Counter()
    for r, lines in enumerate(logs):
        segments, idle = {}, {}
        for line in lines:
            if line.startswith("WAVE_SEGMENTS "):
                owner, g, count = map(int, line.split()[1:])
                if owner != r or g in segments or count != 42:
                    raise ValueError("wrong producer segment count")
                segments[g] = count
            elif line.startswith("WAVE_IDLE "):
                owner, i, arm, *ts = map(int, line.split()[1:])
                if (owner != r or arm != 1 or i in idle or len(ts) != 2*WINDOWS or
                        i not in ranks[r] or ranks[r][i][0][1] != arm):
                    raise ValueError("wrong polling control")
                idle[i] = tuple(zip(ts[::2], ts[1::2]))
        if (segments.keys() != plans.keys() or
                idle.keys() != {i for i, (key, _) in ranks[r].items() if key[1] == 1}):
            raise ValueError("missing control observations")
        for i, envelope in (idle | samples[r]).items():
            (g, arm, *_), ticks = ranks[r][i]
            names = intervals(*graphs[g])
            starts = [0]
            for j, ((ready, _), (a, b)) in enumerate(zip(plans[g].windows, envelope, strict=True)):
                if (ready and names[2*ready-1] == "LatentSum" and arm == 3
                        and (j == 0 or plans[g].windows[j-1][0] != ready)):
                    starts.append(j)
                if not ticks[max(0, 2*ready-1)] <= a < b <= ticks[-1]:
                    raise ValueError("invalid polling interval")
            if arm == 3 and len(starts) != 42:
                raise ValueError("incomplete post-expert groups")
            periods = [(envelope[a][0], envelope[b-1][1]) for a, b in
                       zip(starts, starts[1:]+[WINDOWS])]
            if any(x[1] > y[0] for x, y in zip(periods, periods[1:])):
                raise ValueError("overlapping producer sections")
            counts[arm] += 1
            for k, name in enumerate(names):
                if name == "Experts":
                    totals[arm] += sum(max(0, min(ticks[k+1], b) - max(ticks[k], a))
                                       for a, b in periods)
    if set(counts) != {1, 2, 3} or len(set(counts.values())) != 1:
        raise ValueError("unmatched residency controls")
    return {a: totals[a] / counts[a] / 1e6 for a in counts}


def analyze(root, reference, counters=None, sampled_sweeps=4):
    graphs, ranks = report(root, reference, ["series.json"], True, check_only=True)
    replies = phases(root / "series.json")
    path = check_schedule(graphs, ranks[0], replies)
    logs, samples = [], []
    plans = None
    for r, steps in enumerate(ranks):
        lines = last_session(root / f"serve_r{r}.log").splitlines()
        check_hybrid_counts(lines, r, graphs)
        current, windows = parse(lines, r, graphs, steps)
        if plans is not None and current != plans:
            raise ValueError("producer plans differ across ranks")
        plans = current
        logs.append(lines)
        samples.append(windows)
    split = any(line.startswith("WAVE_SEGMENTS ") for lines in logs for line in lines)
    names = ("Original", "Idle", "Producer", "Segmented") if split else NAMES
    print(f"Matched {len(replies)} cold replies of {len(path)} steps across four GPUs.",
          "First-use release." if next(iter(plans.values())).lead else "Fork release.")
    if split:
        active = segment_controls(logs, graphs, plans, ranks, samples)
        print("Expert ms/step inside first-to-last group envelopes",
              *(f"{names[a]} {active[a]:.4f}" for a in sorted(active)))
    else:
        print("Compact uses 256 threads on 137 gathers.")
    if counters:
        print("Counter run. Timings include profiling overhead.")
    describe(path, ranks, replies, names)
    if not split:
        describe_effects(replies, ranks, len(path))
    describe_placement(*placements(plans, graphs, ranks, samples), names=names)
    uses = use_bins(logs, plans)
    if split and validate_advance(logs, graphs, plans, uses):
        print("Advanced 37 output-gather groups totaling 455.172 MB per step to the latent sum.")
    if uses:
        check_use(plans, ranks, samples, uses, names)
    if counters:
        describe_counters(read_misses(logs, counters, ranks, len(path), sampled_sweeps), names)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--counters", type=Path, nargs=4, metavar=("R0", "R1", "R2", "R3"))
    parser.add_argument("--sampled-sweeps", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    if args.sampled_sweeps != 4 and not args.counters:
        parser.error("--sampled-sweeps requires --counters")
    analyze(args.root, args.reference, args.counters, args.sampled_sweeps)


if __name__ == "__main__":
    main()
