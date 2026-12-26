#!/usr/bin/env python3
"""Measure marginal read capacity on complete, matched speculative steps."""

import argparse
from bisect import bisect_right
from collections import defaultdict
import math
from pathlib import Path
from statistics import mean, median
from typing import NamedTuple

from phase_report import Counters
from replay_report import last_session
from spec_report import intervals, phases
from spec_repeats import load, step_ns

BLOCKS = (0, 2, 2, 8, 8, 32, 32)
CHUNK = 128 * 4 * 16


def arm(i, nsteps=40):
    trial, pos = divmod(i, nsteps)
    if trial == 0:
        return 0
    n = len(BLOCKS)
    return (pos + (trial - 1 if trial <= n else 2*n - trial)) % n


class Reading(NamedTuple):
    size: int
    lag: int
    overrun: int


def parse(lines, rank, steps, windows=False, nsteps=40):
    out = {}
    tag = "WINDOWS " if windows else "FILL "
    for line in lines:
        if not line.startswith(tag):
            continue
        r, i, a, count, *marks = map(int, line.split()[1:])
        if (rank != r or i in out or i not in steps or a != arm(i, nsteps) or
                count != (8 if windows and a else BLOCKS[a]) or len(marks) != count * 3):
            raise ValueError("wrong reader schedule or incomplete CTA data")
        ticks = steps[i][1]
        active = a > 1 if windows else a % 2 == 0 and a != 0
        total = lag = extra = 0
        for start, end, batches in zip(marks[::3], marks[1::3], marks[2::3]):
            if not (ticks[0] <= start < ticks[-1] <= end and batches >= int(active)):
                raise ValueError(f"reader missed the graph at rank {rank}, step {i}")
            if windows and not active and batches:
                raise ValueError("unexpected loads in waiting control")
            lag = max(lag, start - ticks[0])
            extra = max(extra, end - ticks[-1])
            total += batches * CHUNK
        out[i] = Reading(total if active else 0, lag, extra)
    if set(out) != set(steps):
        raise ValueError("missing reader launch")
    return out


class Result(NamedTuple):
    step: float
    size: float
    expert: float
    exchange: float
    draft: float


def observations(ranks, records, offsets, path):
    n = len(BLOCKS)
    nsteps = len(path)
    if not 25 <= nsteps <= 99 or offsets != list(range(nsteps, nsteps * (1 + 2*n), nsteps)):
        raise ValueError("expected one conditioning burst and two opposite rotations")
    for sweep in range(2):
        cells = []
        for pos in range(1, nsteps-2):
            labels = intervals(*path[pos][0])
            experts = [j for j, name in enumerate(labels) if name == "Experts"]
            if len(experts) != 41:
                raise ValueError("wrong expert interval count")
            by_arm = {}
            for off in offsets[sweep*n:(sweep+1)*n]:
                i = off + pos
                ticks = [rank[i][1] for rank in ranks]
                by_arm[arm(i, nsteps)] = Result(
                    step_ns(ranks, i), mean(rec[i].size for rec in records),
                    mean(sum(t[j+1] - t[j] for j in experts) for t in ticks),
                    mean(sum(t[j+1] - t[j] for j in range(1, 433, 2)) for t in ticks),
                    mean(t[-1] - t[434] for t in ticks))
            if sorted(by_arm) != list(range(n)):
                raise ValueError("incomplete rotation")
            cells.append(by_arm)
        yield cells


def describe(cells, rate):
    def avg(a):
        return Result(*map(mean, zip(*(row[a] for row in cells))))

    original = avg(0)
    print(f"Unloaded mean {original.step/1e6:.3f} ms over {len(cells)} interior positions.")
    print("CTAs  Resident ms  Streaming ms  Requested GB  GB/s   ΔvsOff ms   ΔvsWait ms"
          "    Δ/serial   Expert Δms   Exchange Δms   Draft Δms")
    for a in range(2, len(BLOCKS), 2):
        wait, read = avg(a-1), avg(a)
        diff = read.step - wait.step
        print(f"{BLOCKS[a]:4} {wait.step/1e6:12.3f} {read.step/1e6:13.3f} {read.size/1e9:13.4f}"
              f" {read.size/read.step:6.2f} {(read.step-original.step)/1e6:11.3f}"
              f" {diff/1e6:12.3f} {diff*rate/read.size:11.3f}"
              f" {(read.expert-wait.expert)/1e6:12.3f} {(read.exchange-wait.exchange)/1e6:14.3f}"
              f" {(read.draft-wait.draft)/1e6:11.3f}")


def segments(shape):
    """Group the first 216 exchanges together and cover the rest of the step through the next start."""
    names = intervals(*shape)
    groups = []
    for j in range(0, 432, 2):
        label = names[j]
        if label in ("Sliding", "Indexed"):
            label = "Attention"
        elif label == "Start":
            label = "LowQKV"
        groups.append((label, j, j+1))
        groups.append(("Exchange", j+1, j+2))
    groups.extend([("Head", 432, 434), ("Draft", 434, len(names)),
                   ("Between", len(names), len(names)+1)])
    return groups


def account(cells, layout, plain, sampled, stamps, counters):
    if len(stamps) != len(plain) or len(plain) != len(sampled) or layout[-1][-1] != len(stamps)-1:
        raise ValueError("incomplete stage coverage")
    volumes = [[counters.at(t+shift) for t in stamps] for shift in (0, -5000, 5000)]
    for name, j, k in layout:
        c = cells[name]
        c[0] += plain[k] - plain[j]
        c[1] += sampled[k] - sampled[j]
        for h, v in enumerate(volumes, 2):
            c[h] += v[k] - v[j]


def paired_misses(root, files, ranks, offsets, path):
    """Align each sampled burst separately using its own bracket of read pulses."""
    if (len(set(p.resolve() for p in files)) != 4 or
            len(phases(root / "series.json")) != 8 or len(phases(root / "pm1.json")) != 7):
        raise ValueError("expected four counters and exactly the reverse rotation sampled")
    nsteps = len(path)
    out = []
    cells = [defaultdict(lambda: [0.] * 5) for _ in BLOCKS]
    layouts = [segments(graph) for graph, _, _ in path]
    for r, counter_file in enumerate(files):
        anchors, pulses = {}, {}
        for line in last_session(root / f"serve_r{r}.log").splitlines():
            if not line.startswith(("CALIBRATE ", "PULSES ")):
                continue
            kind, *fields = line.split()
            rank, width, i, *ns = map(int, fields)
            table = anchors if kind == "CALIBRATE" else pulses
            if r != rank or width != 1 or i in table:
                raise ValueError("invalid or duplicate clock marker")
            table[i] = ns
        starts = {0, *offsets}
        if set(anchors) != starts or set(pulses) != starts | {s+nsteps-1 for s in starts}:
            raise ValueError("missing or extra calibration")
        with counter_file.open() as src:
            counters = Counters(src)
        samples = {}
        shifts = []
        for start in offsets[len(BLOCKS):]:
            low, high = anchors[start]
            if not 0 <= high - low < 100000:
                raise ValueError("unbracketed GPU clock")
            left, right = pulses[start], pulses[start+nsteps-1]
            guess = (low + high) // 2
            a, b = (counters.align(p, guess) for p in (left, right))
            shifts.extend((a, b))
            if (abs(a-b) > 100000 or left[-1] >= ranks[r][start][1][0] or
                    right[0] <= ranks[r][start+nsteps-1][1][-1]):
                raise ValueError("unstable clock or train inside measured work")
            def convert(t):
                return t + guess + a + round((t-left[-1])*(b-a)/(right[0]-left[-1]))

            ticks = [convert(ranks[r][i][1][0]) for i in range(start+1, start+nsteps-1)]
            measured = list(map(counters.at, ticks))
            first = bisect_right(counters.times, ticks[0]) - 1
            last = bisect_right(counters.times, ticks[-1])
            if any(counters.times[j+1] - counters.times[j] > 50000 for j in range(first, last)):
                raise ValueError("counter gap above 50 µs")
            for i, (x, y) in enumerate(zip(measured, measured[1:]), start+1):
                samples[i] = y-x
                # Reverse rotation, same scalar cursor and same reader on all four ranks.
                pos = i - start
                peer = next(s+pos for s in offsets[:len(BLOCKS)] if arm(s+pos, nsteps) == arm(i, nsteps))
                rank = ranks[r]
                plain = [*rank[peer][1], rank[peer+1][1][0]]
                sampled = [*rank[i][1], rank[i+1][1][0]]
                account(cells[arm(i, nsteps)], layouts[pos], plain, sampled, list(map(convert, sampled)), counters)
        print(f"Rank {r} aligned 7 sampled bursts, offsets {min(shifts)/1e3:.2f}"
              f" through {max(shifts)/1e3:.2f} µs.")
        out.append(samples)
    misses = {i: mean(t[i] for t in out) for i in out[0]}
    for a, data in enumerate(cells):
        volume = sum(v for i, v in misses.items() if arm(i, nsteps) == a)
        if not math.isclose(sum(v[2] for v in data.values()), volume * len(ranks)):
            raise ValueError("stage accounting lost traffic")
    return misses, cells


def describe_stages(cells, nsteps):
    print("Read minus resident, per step per GPU. Shift both endpoints of every interval.")
    print("CTAs Stage          Free Δms    PM Δms   PM ΔMB    −5 µs    +5 µs")
    for a in range(2, len(cells), 2):
        for key, values in cells[a].items():
            diff = [(x-y)/(4*(nsteps-3)*1e6) for x, y in zip(values, cells[a-1][key])]
            print(f"{BLOCKS[a]:4} {key:13} {diff[0]:9.3f} {diff[1]:9.3f}",
                  *(f"{v:8.2f}" for v in diff[2:]))


def describe_misses(sweeps, offsets, misses, nsteps):
    plain, sampled = sweeps
    print("Paired estimates use the sampled misses, subtract the sampled reader operands,"
          " add unprofiled reader operands and divide by unprofiled time.")
    print("Arm   Free ms  Sample ms  Free GB  Sample GB   Miss GB   Residual GB"
          "   PM GB/s   Estimated GB/s")
    for a in range(len(BLOCKS)):
        before = [row[a] for row in plain]
        after = [row[a] for row in sampled]
        free_ns, pm_ns = [mean(v.step for v in cells) for cells in (before, after)]
        free, pm = [mean(v.size for v in cells) for cells in (before, after)]
        indices = [off + k for off in offsets[len(BLOCKS):] for k in range(1, nsteps-2)
                   if arm(off+k, nsteps) == a]
        if len(indices) != len(before):
            raise ValueError("incomplete measured rotation")
        miss = mean(misses[i] for i in indices)
        print(f"{a:3} {free_ns/1e6:9.3f} {pm_ns/1e6:10.3f} {free/1e9:8.4f} {pm/1e9:10.4f}"
              f" {miss/1e9:9.4f} {(miss-pm)/1e9:13.4f} {miss/pm_ns:9.2f}"
              f" {(miss-pm+free)/free_ns:16.2f}")


def describe_windows(cells, rate):
    print(f"{len(cells)} positions. Same eight resident blocks for all modes except Off.")
    print("Issue          Step ms  Read MB   Δwait ms   Median Δ   Δ/serial  Exchange Δ   Expert Δ")
    for a, name in enumerate(("Off", "Wait", "Exchange", "Reduction", "Gather", "Outside", "All")):
        rows = [row[a] for row in cells]
        size = mean(v.size for v in rows)
        delta = [row[a].step - row[1].step for row in cells]
        ratio = f"{mean(delta)*rate/size:9.3f}" if size else "        -"
        print(f"{name:13} {mean(v.step for v in rows)/1e6:8.3f} {size/1e6:8.2f}"
              f" {mean(delta)/1e6:10.3f} {median(delta)/1e6:10.3f} {ratio}"
              f" {mean(row[a].exchange-row[1].exchange for row in cells)/1e6:11.3f}"
              f" {mean(row[a].expert-row[1].expert for row in cells)/1e6:10.3f}")


def report(root, reference, rate, files=None, windows=False):
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("need a positive streaming reference in GB/s")
    paths = ["series.json", "pm1.json"] if files else ["series.json"]
    ranks, offsets, path = load(root, reference, paths)
    records = [parse(last_session(root / f"serve_r{r}.log").splitlines(), r, steps, windows, len(path))
               for r, steps in enumerate(ranks)]
    for r, data in enumerate(records):
        print(f"Rank {r} max start lag {max(v.lag for v in data.values())/1000:.2f} µs,"
              f" max finish overrun {max(v.overrun for v in data.values())/1000:.2f} µs.")
    print("Reader bytes count checked operands per GPU. No inference of physical DRAM traffic.")
    print(f"Δ/serial divides read minus resident time by reader bytes at {rate:g} GB/s.")
    sweeps = list(observations(ranks, records, offsets, path))
    if files:
        describe(sweeps[0], rate)
        misses, cells = paired_misses(root, files, ranks, offsets, path)
        describe_misses(sweeps, offsets, misses, len(path))
        describe_stages(cells, len(path))
        return
    for title, cells in zip(("Forward", "Reverse", "Combined"), [*sweeps, sum(sweeps, [])]):
        print(title)
        if windows:
            describe_windows(cells, rate)
        else:
            describe(cells, rate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--stream-gbps", type=float, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--counters", type=Path, nargs=4,
                      help="PM traces in rank order for the reverse rotation")
    mode.add_argument("--windows", action="store_true", help="analyze hy41_spec_windows")
    args = parser.parse_args()
    report(args.root, args.reference, args.stream_gbps, args.counters, args.windows)
