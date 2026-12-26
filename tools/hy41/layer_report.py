#!/usr/bin/env python3
"""Collect or summarize the short-context TP4 layer intervention experiment."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median
import sys
import time

from replay_report import last_session, signature

STEPS = {1: 99, 8: 47}
MODES = ("Original", "Locked", "Fixed", "Experts", "Fixed+Experts", "Release",
         "Fixed+Release", "Experts+Release", "All")
REPEATS = 1 + 2 * len(MODES)
GROUPS = ("LowQKV", "Attention", "FFNInput", "Latent", "FFNOutput", "Other")
WAITS = ("Original", "Locked", "Release", *(f"Release {g}" for g in GROUPS),
         *(f"Wait {g}" for g in GROUPS))
WAIT_STEPS = {1: STEPS[1]}


def mode(index, steps, modes=MODES):
    rep, pos = divmod(index, steps)
    if rep == 0:
        return -1
    return (min(rep - 1, 2 * len(modes) - rep) + pos * (pos + 1) // 2) % len(modes)


def collect(root, host, port, *, widths=None, repeats=None):
    """Stagger clients inside one admission window to repeat the exact row order."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import serve_load
    import timed_load

    widths = STEPS if widths is None else widths
    repeats = REPEATS if repeats is None else repeats
    model = serve_load.served_model(host, port)
    load = timed_load.TimedLoad()
    for width, steps in widths.items():
        path = root / f"repeated{width}.json"
        if path.exists():
            raise ValueError(f"{path} already exists, start a fresh diagnostic world")
        phases = []
        for rep in range(repeats):
            before = load.settle(host, port, [])
            requests = [{} for _ in range(width)]
            jobs = []
            with ThreadPoolExecutor(max_workers=width) as workers:
                for i, record in enumerate(requests):
                    jobs.append(workers.submit(serve_load.stream_one, host, port, model,
                                               serve_load.CLASSES["code"][i], steps + 1,
                                               False, record, prompt_class="code"))
                    if width > 1:
                        time.sleep(0.009)
                for job in jobs:
                    job.result()
            for record in requests:
                if record.get("error"):
                    raise RuntimeError(record["error"])
            after = load.settle(host, port, requests)
            engine = {k: after[k] - before[k] for k in timed_load.COUNTERS}
            engine["decode_tokens"] = engine["tokens_generated"] - engine["prompts_prefilled"]
            phase = {"engine": engine, "requests": requests}
            shape = signature(phase)
            if (shape[:3] != (steps, steps * width, steps * width)
                    or (phases and shape != signature(phases[0]))):
                raise ValueError(f"unexpected cold burst at width {width}, repeat {rep}")
            phases.append(phase)
            path.write_text(json.dumps({"phases": phases}))
            print(f"{width} rows, cold burst {rep + 1}/{repeats}", flush=True)


def samples(lines, rank, modes=MODES, widths=STEPS):
    layouts = {w: 0 for w in widths}
    readings = {w: [] for w in widths}
    for line in lines:
        if not line.startswith("HY41_LAYER "):
            continue
        _, kind, who, w, *values = line.split()
        w = int(w)
        if int(who) != rank or w not in widths:
            raise ValueError(f"unexpected rank or width in {line}")
        if kind == "layout":
            if tuple(map(int, values)) != (2292498432, 334, 82, 1068288 * w):
                raise ValueError(f"unexpected weight or message layout in {line}")
            layouts[w] += 1
        elif kind == "sample":
            index, arm, elapsed, errors, first, code = values
            value = float(elapsed)
            if (int(index) != len(readings[w]) or int(arm) != mode(int(index), widths[w], modes)
                    or not math.isfinite(value) or value <= 0
                    or (errors, first, code) != ("0", "-1", "0")):
                raise ValueError(f"failed or misordered replay in {line}")
            readings[w].append(value)
        else:
            raise ValueError(f"unrecognized diagnostic line {line}")
    for w, steps in widths.items():
        if layouts[w] != 2 or len(readings[w]) != steps * (1 + 2 * len(modes)):
            raise ValueError(f"incomplete run on rank {rank} at {w} rows")
    return readings


def indices(steps, pos, arm, modes=MODES):
    """Indices of the two sweeps at the same token position in opposite orders."""
    rep = (arm - pos * (pos + 1) // 2) % len(modes)
    return tuple(steps * i + pos for i in (1 + rep, 2 * len(modes) - rep))


def position_mean(values, steps, pos, arm, modes=MODES):
    return mean(values[i] for i in indices(steps, pos, arm, modes))


def arm_statistics(ranks, steps, arm, modes=MODES):
    """Pair by rank and position before pooling. Keep skewed observations visible."""
    positions = (steps - 2) // len(modes) * len(modes)
    times, changes, spreads = [], [], []
    for p in range(1, positions + 1):
        times.append(mean(position_mean(r, steps, p, arm, modes) for r in ranks))
        changes.append([position_mean(r, steps, p, arm, modes) - position_mean(r, steps, p, 1, modes)
                        for r in ranks])
        for i in indices(steps, p, arm, modes):
            values = [r[i] for r in ranks]
            spreads.append(max(values) - min(values))
    return times, list(map(mean, changes)), list(map(median, zip(*changes))), max(spreads)


def wait_effects(ranks, steps):
    """Compare the same edge removal with all other waits present and absent."""
    positions = range(1, 1 + (steps - 2) // len(WAITS) * len(WAITS))
    for group, name in enumerate(GROUPS):
        for context, before, after in (("First", 1, 3 + group),
                                       ("Last", 3 + len(GROUPS) + group, 2)):
            pairs = []
            for pos in positions:
                base = indices(steps, pos, before, WAITS)
                arm = indices(steps, pos, after, WAITS)
                pairs.append([mean(r[i] - r[j] for r in ranks) for i, j in zip(base, arm)])
            savings = list(map(mean, pairs))
            yield (name, context, mean(savings), median(savings), sum(d > 0 for d in savings),
                   *map(mean, zip(*pairs)))


def report(root, reference, *, waits=False):
    modes, widths = (WAITS, WAIT_STEPS) if waits else (MODES, STEPS)
    repeats = 1 + 2 * len(modes)
    streams = [(root / f"serve_rank{rank}.ops").read_bytes() for rank in range(4)]
    if not streams[0] or len({hashlib.sha256(s).digest() for s in streams}) != 1:
        raise ValueError("missing or unequal operation streams")
    ranks = [samples(last_session(root / f"serve_r{r}.log").splitlines(), r, modes, widths)
             for r in range(4)]
    for width, steps in widths.items():
        ref, = json.loads((reference / f"free{width}.json").read_text())["phases"]
        control = signature(ref)
        phases = json.loads((root / f"repeated{width}.json").read_text())["phases"]
        if (control[:3] != (steps, steps * width, steps * width)
                or len(phases) != repeats or any(signature(p) != control for p in phases)):
            raise ValueError(f"mismatched prompts, replies or steps at width {width}")
        # Drop endpoints and use complete predecessor cycles for the estimate.
        positions = (steps - 2) // len(modes) * len(modes)
        print(f"{width} rows, {positions} paired positions, {width * repeats} cold replies")
        print("All timings in ms. Changes and wins are relative to Locked.")
        print("Mode                   Graph     Change    Median  Wins    Rank medians     Max rank spread")
        for arm, name in enumerate(modes):
            times, diff, medians, spread = arm_statistics([r[width] for r in ranks], steps, arm, modes)
            print(f"{name:<21} {mean(times):7.3f} {mean(diff):+10.3f} {median(diff):+9.3f}"
                  f" {sum(d < 0 for d in diff):5d}  {min(medians):+7.3f}..{max(medians):+7.3f}"
                  f" {spread:18.3f}")
        if waits:
            print("Savings from releasing a group first or last, positive is faster, ms.")
            print("Group       Order     Mean   Median  Wins   Sweep 1  Sweep 2")
            for row in wait_effects([r[width] for r in ranks], steps):
                print("{:11} {:6} {:+7.3f} {:+8.3f} {:5} {:+9.3f} {:+8.3f}".format(*row))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="log directory of the diagnostic world")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--collect", action="store_true", help="run against a fresh layer replay")
    action.add_argument("--reference", type=Path, help="ordinary cold free1.json and free8.json")
    parser.add_argument("--waits", action="store_true",
                        help="use the one-row hy41_wait_replay schedule")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18741)
    args = parser.parse_args()
    if args.collect:
        if args.waits:
            collect(args.root, args.host, args.port, widths=WAIT_STEPS, repeats=1 + 2 * len(WAITS))
        else:
            collect(args.root, args.host, args.port)
    else:
        report(args.root, args.reference, waits=args.waits)
