#!/usr/bin/env python3
"""Decompose TP4 write-transport dependencies without synchronizing clocks across hosts."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from statistics import mean, median

from phase_report import MESSAGES, STEPS, labels
from replay_report import last_session, signature


class LocalClock:
    """Interpolate local GPU-minus-host offset between ordered ping-pongs."""

    def __init__(self, values):
        if len(values) < 3 or any(b[0] <= a[0] for a, b in zip(values, values[1:])):
            raise ValueError("missing or unordered clock calibrations")
        self.host = [h for h, _, _ in values]
        self.offset = [(a + b) / 2 for h, a, b in values]
        self.radius = [(b - a) / 2 for h, a, b in values]
        if min(self.radius) < 0 or max(self.radius) > 1000:
            raise ValueError("inconsistent clock or calibration uncertainty above one microsecond")

    def convert(self, t):
        i = bisect_right(self.host, t) - 1
        if i < 0 or i + 1 >= len(self.host):
            raise ValueError("clock calibrations do not bracket the trace")
        frac = (t - self.host[i]) / (self.host[i + 1] - self.host[i])
        return t + self.offset[i] + frac * (self.offset[i + 1] - self.offset[i])


@dataclass(slots=True)
class Sample:
    start: int
    stage: int
    done: int
    ready: float
    posts: list
    arrivals: list

    def intervals(self):
        # Average over *all* receivers. Incoming and outgoing edge sets
        # agree. Keeping both subtractions local cancels clock origins.
        latest = max(self.arrivals)
        sent = sum(self.posts) / len(self.posts)
        observed = sum(self.arrivals) / len(self.arrivals)
        return (self.stage - self.start, self.ready - self.stage,
                sent - self.ready, observed - sent, latest - observed,
                self.done - latest)


def entry_intervals(previous, current):
    """Elapsed on just one GPU, starting from the preceding sampler."""
    if not previous.done <= current.start <= current.done:
        raise ValueError("overlapping sampler and next exchange")
    return (current.start - previous.done, current.done - current.start,
            current.done - previous.done)


def parse(log, rank, *, shape=None):
    windows, messages = shape if shape is not None else (sum(STEPS.values()), MESSAGES)
    norms, rows, counts = [], [], []
    for line in log.splitlines():
        if not line.startswith("DEP_"):
            continue
        tag, owner, *raw = line.split()
        if int(owner) != rank:
            raise ValueError("trace owner mismatch")
        nums = tuple(map(int, raw))
        if tag == "DEP_CLOCK" and len(nums) == 3:
            norms.append(nums)
        elif tag == "DEP_ROW" and len(nums) == 21:
            rows.append(nums)
        elif tag == "DEP_END" and len(nums) == 1:
            counts.append(nums[0])
        else:
            raise ValueError(f"malformed trace on rank {rank}")
    if counts != [len(rows)] or len(rows) != messages * windows:
        raise ValueError(f"truncated or extra TP4 data on rank {rank} ({len(rows)} rows)")
    clock = LocalClock(norms)
    samples, keys = [], []
    previous = 0
    for i, row in enumerate(rows):
        win, gen, node, kind, elems, start, stage, done, ready, *stamp = row
        if ((win, node) != (1 + i // messages, i % messages) or
                gen <= previous or (node and gen != previous + 1) or kind not in (0, 1, 2)):
            raise ValueError(f"lost generation on rank {rank} at {i}")
        previous = gen
        if not 0 < start <= stage <= done or (node and start < samples[-1].done):
            raise ValueError(f"unordered GPU events at rank {rank} gen {gen}")
        post = [clock.convert(v) if v else 0 for v in stamp[:6]]
        obs = stamp[6:]
        if kind == 0:  # last verified chunk per peer, after both rails
            if any(obs[1::2]):
                raise ValueError("unexpected rail observations for a proof")
            obs = obs[::2]
            post = [max(post[j:j+2]) for j in (0, 2, 4)]
        elif kind == 2:  # wide reduction, one barrier per receiver
            if any(obs[1:]):
                raise ValueError("unexpected peer observations for a barrier")
            obs = obs[:1]
            post = [max(post)]
        else:
            post = [t for t in post if t]
            obs = [t for t in obs if t]
            if len(obs) != len(post) or len(post) != 6:
                raise ValueError(f"incomplete gather on rank {rank} gen {gen}")
        if not all(t and start <= t <= done for t in obs) or not all(t >= clock.convert(ready) for t in post):
            raise ValueError(f"bad post or receipt at rank {rank} gen {gen}")
        keys.append((win, gen, node, kind, elems, len(obs)))
        samples.append(Sample(start, stage, done, clock.convert(ready), post, obs))
    return keys, samples, clock


def load(root, reference):
    ops, ranks, layout = set(), [], None
    for rank in range(4):
        data = (root / f"serve_rank{rank}.ops").read_bytes()
        if not data:
            raise ValueError("empty operation stream")
        ops.add(hashlib.sha256(data).digest())
        keys, samples, clock = parse(last_session(root / f"serve_r{rank}.log"), rank)
        if layout is not None and layout != keys:
            raise ValueError("inconsistent generation metadata")
        layout = keys
        ranks.append(samples)
        print(f"rank {rank} clocks {len(clock.host)} half bracket ns "
              f"median {median(clock.radius):.0f} max {max(clock.radius):.0f}")
    if len(ops) != 1:
        raise ValueError("operation streams differ across ranks")
    i = 0
    for width, steps in STEPS.items():
        phase, = json.loads((root / f"free{width}.json").read_text())["phases"]
        expected, = json.loads((reference / f"free{width}.json").read_text())["phases"]
        result = signature(phase)
        if (result != signature(expected) or result[:3] != (steps, steps * width, steps * width)
                or len(result[-1]) != width):
            raise ValueError("unexpected workload or responses")
        inventory = [item[3:] for item in layout[i:i+MESSAGES]]
        shape = [elems // width * (-1 if kind == 1 else 1) for kind, elems, _ in inventory]
        categories = labels(shape)[::2][:MESSAGES]
        windows, entries = [], []
        for j in range(steps):
            if inventory != [item[3:] for item in layout[i:i+MESSAGES]]:
                raise ValueError("graph inventory changed")
            if 0 < j < steps - 1:
                windows.append(list(zip(*(r[i:i+MESSAGES] for r in ranks))))
                entries.append([entry_intervals(r[i-1], r[i]) for r in ranks])
            i += MESSAGES
        print(f"\nConcurrency {width}, means in us from preceding sampler completion")
        print("rank   to first entry   first gather   through gather")
        for rank, values in enumerate(zip(*entries)):
            print(f"{rank:4}", *(f"{mean(col) / 1000:14.2f}" for col in zip(*values)))
        yield width, categories, inventory, windows


def describe(width, categories, inventory, windows):
    print(f"Concurrency {width}, {len(windows)} interior steps, mean us per exchange")
    print("following       count   stage  notify   issue  remote  spread    tail   total    ms/step")
    groups = defaultdict(list)
    for i, (kind, _, _) in enumerate(inventory[:-1]):
        groups[categories[i] + (":g" if kind == 1 else ":r")].append(i)
        groups["gathers" if kind == 1 else "reductions"].append(i)
    groups["interior"] = list(range(1, MESSAGES - 1))
    groups["all"] = list(range(MESSAGES - 1))
    for name, indices in groups.items():
        values = [s.intervals() for w in windows for i in indices for s in w[i]]
        parts = [sum(col) / (len(values) * 1000) for col in zip(*values)]
        total = sum(parts)
        print(f"{name:14} {len(indices):6}", *(f"{p:7.3f}" for p in parts),
              f"{total:7.3f} {total*len(indices)/1000:10.4f}")
    for name in ("gathers", "reductions"):
        last, senders, lag, delta, bwidth = Counter(), Counter(), [], [], []
        for w in windows:
            for i in groups[name]:
                row = w[i]
                if len(row[0].arrivals) < 3:
                    continue
                for r, receiver in enumerate(row):
                    t = receiver.arrivals
                    p = t.index(max(t)) // (len(t) // 3)
                    sender = p + (p >= r)
                    last[(r - sender) % 4] += 1
                    senders[sender] += 1
                    lag.append(max(t) - min(t))
                    delta.append(max(receiver.posts) - min(receiver.posts))
                    if len(t) == 6:
                        bwidth.extend(abs(a - b) for a, b in zip(t[::2], t[1::2]))
        if last:
            print(f"{name}: last by sender {dict(sorted(senders.items()))}, "
                  f"last by cyclic destination 1/2/3 {dict(sorted(last.items()))}")
            rails = f", within peer {mean(bwidth)/1000:.3f} us" if bwidth else ""
            print(f"  mean span of posts {mean(delta)/1000:.3f} us, "
                  f"receipts {mean(lag)/1000:.3f} us{rails}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    args = parser.parse_args()
    for data in load(args.directory, args.reference):
        describe(*data)
