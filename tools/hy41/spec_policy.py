#!/usr/bin/env python3
"""Compare scalar DFly policies on cold prompts, allowing different verification paths."""

import argparse
import json
import math
from pathlib import Path
import random
import sys

from replay_report import signature
from spec_report import phases, summary

CLASSES = ("code", "prose", "chat", "math", "json")
INDICES = (0, 12, 13, 1, 2, 14, 15, 3)


def corpus(long):
    if long:
        # Allow room for the module preambles on the longer code tasks.
        return [(name, i, 512 if name == "code" and i in (1, 2, 3) else 256)
                for i in INDICES for name in ("code", "json")]
    return ([(name, i, 64) for i in INDICES for name in CLASSES]
            + [(name, 0, 256) for name in CLASSES])


def run(args):
    collect(args, corpus(args.long), 2 if args.paired else 1)


def collect(args, cases, repeats):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import serve_load
    from timed_load import TimedLoad

    model = serve_load.served_model(args.host, args.port)
    load, replies = TimedLoad(), []
    with args.output.open("x") as f:
        for name, i, limit in cases:
            for _ in range(repeats):
                load.phase(args.host, args.port, model, 1, limit, False, i,
                           serve_load.CLASSES[name], 0, name + " ", replies)
                replies[-1]["index"] = i
                signature(replies[-1])
        json.dump(dict(phases=replies), f, indent=2, allow_nan=False)


def match(before, after, long):
    """Match whole answers. Attempt and acceptance counts can change with the policy."""
    cases = corpus(long)
    if len(cases) != len(before) or len(cases) != len(after):
        raise ValueError("incomplete paired corpus")
    for (name, i, limit), a, b in zip(cases, before, after):
        for p in (a, b):
            if (p["concurrency"] != 1 or (p["class"], p["index"]) != (name, i)
                    or len(p["requests"]) != 1):
                raise ValueError("wrong class, prompt order or concurrency")
            rate, cold, _, _, steps, live, tokens, attempts, accepts = summary([p])
            if (not (math.isfinite(rate) and rate > 0 and math.isfinite(cold) and cold > 0)
                    or steps != live or tokens != limit - 1
                    or p["requests"][0]["usage"]["completion_tokens"] != limit
                    or not steps >= attempts[0] >= attempts[1] >= attempts[2]
                    or not accepts[0] >= accepts[1] >= accepts[2]
                    or not 0 <= steps + sum(accepts) - tokens <= 3):
                raise ValueError("unexpected scalar decode budget or depth statistics")
        if signature(a)[3:] != signature(b)[3:]:
            raise ValueError(f"prompt or completion changed at {name} {i}")
    return list(zip(cases, before, after))


def paired_interval(pairs):
    """Resample prompts within class. Keep repeated measurements of a prompt together."""
    groups = {}
    times = {}
    for case, a, b in pairs:
        old, new = times.get(case, (0., 0.))
        times[case] = old + a["engine"]["step_ms"], new + b["engine"]["step_ms"]
    for (kind, _, _), pair in times.items():
        groups.setdefault(kind, []).append(pair)
    if min(map(len, groups.values())) < 2:
        return None
    rng = random.Random(151)
    gains = []
    for _ in range(10000):
        samples = [rng.choice(group) for group in groups.values() for _ in group]
        before, after = map(sum, zip(*samples))
        gains.append(100 * (before / after - 1))
    gains.sort()
    return gains[249], gains[9749]


def describe(pairs, label):
    wins = sum(a["engine"]["step_ms"] > b["engine"]["step_ms"] for _, a, b in pairs)
    print(f"{label}, faster on {wins}/{len(pairs)}")
    for name, group in zip(("Previous", "Candidate"), tuple(zip(*pairs))[1:]):
        rate, cold, step, _, steps, _, tokens, attempts, accepts = summary(group)
        print(f"{name:9} {rate:10.3f} {cold:12.5f} {step:9.3f} {steps:6} {tokens:6}"
              f" {sum(attempts):8} {sum(accepts):7} {sum(attempts)-sum(accepts):9}")


def compare(args):
    report(match(phases(args.previous), phases(args.candidate), args.long))


def report(pairs):
    print("Policy   Decode_t/s  Cold_prefill_s  Step_ms  Steps Tokens Attempts Accepts Rejected")
    for budget in sorted({case[2] for case, _, _ in pairs}):
        rows = [p for p in pairs if p[0][2] == budget]
        describe(rows, f"C1, {budget} tokens")
        interval = paired_interval(rows)
        if interval:
            lo, hi = interval
            print(f"Paired prompt resampling, 2.5th to 97.5th percentile change {lo:+.2f}% to {hi:+.2f}%")
        for key in CLASSES:
            group = [p for p in rows if p[0][0] == key]
            if group:
                describe(group, key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    measure = sub.add_parser("run")
    measure.add_argument("host")
    measure.add_argument("port", type=int)
    measure.add_argument("output", type=Path)
    measure.add_argument("--paired", action="store_true", help="repeat each case twice for hy41_spec_pair")
    measure.set_defaults(func=run)
    check = sub.add_parser("compare")
    check.add_argument("previous", type=Path)
    check.add_argument("candidate", type=Path)
    check.set_defaults(func=compare)
    for cmd in (measure, check):
        cmd.add_argument("--long", action="store_true", help="256/512-token code and JSON sweep")
    args = parser.parse_args()
    args.func(args)
