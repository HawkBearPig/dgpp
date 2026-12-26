#!/usr/bin/env python3
"""Fit a continuation value on complete DFly cursor traces and check live decisions."""

import argparse
from math import exp
from pathlib import Path

from replay_report import last_session, signature
from spec_policy import corpus, match, report
from spec_positions import advances, continuation, load, parse, reconcile
from spec_report import phases, summary

# Median width costs in ms from the independent first paired sweep.
COST = (27.419056, 31.479764, 35.810824, 40.560368)
PROBABILITY = (-1.52925882, .50921554, .10144110, -.12482999, -.21377792,
               .14087020, .40700578, .02770844)
VALUE = (20.93712399, .57169956, .78968702, -.68052242, -7.42346923, -3.49283737)


def features(prefix, step):
    p = [1 / (1 + exp(1.708 - .469*c - .127*g)) for c, g in zip(step.confidence, step.gaps)]
    history = list(prefix)
    for i, word in enumerate(step.ids):
        agree = differ = 0
        for length in range(1, min(len(history), 4)+1):
            for j in range(length, len(prefix)):
                if list(prefix[j-length:j]) == history[-length:]:
                    if prefix[j] == word:
                        agree = length
                    else:
                        differ = length
        pos = (float(i == 1), float(i == 2))
        yield ((1., step.confidence[i], step.gaps[i], *pos,
                min(prefix.count(word), 3), agree, differ), (1., *pos, *p))
        history.append(word)


def dot(x, y):
    return sum(a*b for a, b in zip(x, y, strict=True))


def decide(prefix, step, probability=PROBABILITY, value=VALUE):
    if not prefix or step.remaining <= 4:
        return step.selected
    survival, gain, best, winner = 1., 0., 0., 0
    for d, (x, v) in enumerate(features(prefix, step), 1):
        survival /= 1. + exp(-dot(x, probability))
        gain += survival * dot(v, value) - (COST[d] - COST[d-1])
        if gain > best:
            best, winner = gain, d
    return winner


def fit(data):
    import numpy as np
    rows, targets, prices, values = [], [], [], []
    for _, _, full, tokens in data:
        matches = advances(full, tokens)
        v, _ = continuation(matches, COST)
        for i, step in enumerate(full[1:], 1):
            for j, (x, y) in enumerate(features(tokens[:i], step)):
                if i + j + 1 >= len(full):
                    break
                rows.append(x)
                targets.append(float(matches[i] > j))
                if matches[i] == j:
                    break
                prices.append(y)
                values.append(v[i+j+1] - v[i+j+2])
    x, y = np.asarray(rows), np.asarray(targets)
    w = np.zeros(x.shape[1])
    reg = .1*np.eye(len(w))
    for _ in range(32):
        p = 1/(1+np.exp(-x @ w))
        update = np.linalg.solve((x.T*(p*(1-p))) @ x + reg, x.T @ (p-y) + reg @ w)
        w -= update
        if max(abs(update)) < 1e-9:
            break
    z = np.asarray(prices)
    price = np.linalg.solve(z.T @ z + .1*np.eye(z.shape[1]), z.T @ values)
    return tuple(np.round(w, 8)), tuple(np.round(price, 8))


def simulate(data, probability, value):
    base_ms = candidate_ms = ideal_ms = 0.
    for _, ordinary, full, tokens in data:
        matches = advances(full, tokens)
        actions = [ordinary[0].rows-1]
        actions.extend(decide(tokens[:i], full[i], probability, value) for i in range(1, len(tokens)))
        base_ms += sum(COST[p.rows-1] for p in ordinary)
        candidate_ms += continuation(matches, COST, actions)[0][0]
        ideal_ms += continuation(matches, COST)[0][0]
    return base_ms, candidate_ms, ideal_ms


def train(args):
    data = load(args.root)
    training = [item for item in data if 4 <= item[0][1] < 12]
    probability, value = fit(training)
    print("Logit", *probability)
    print("Value", *value)
    held = [item for item in data if item not in training and item[0][2] == 64]
    print("Simulated ms at median graph prices. Previous, candidate, perfect knowledge.")
    cv = []
    for index in range(4, 12):
        model = fit([item for item in training if item[0][1] != index])
        cv.append(simulate([item for item in training if item[0][1] == index], *model))
    print("Cross validation", *map(sum, zip(*cv)))
    print("Held out", *simulate(held, probability, value))
    for item in data:
        if item[0][2] == 256:
            print(item[0], *simulate([item], probability, value))


def check_groups(root, reference, *, long_only=False):
    ranks = [(root / f"serve_rank{r}.ops").read_bytes() for r in range(4)]
    if not ranks[0] or len(set(ranks)) != 1:
        raise ValueError("operation stream mismatch")
    markers = records = None
    for r in range(4):
        lines = last_session(root / f"serve_r{r}.log").splitlines()
        current = parse(lines, r)
        flags = [tuple(map(int, s.split()[1:])) for s in lines if s.startswith("SPEC_CONTINUATION ")]
        expected = [(r, i, (0, 1, 1, 0)[i % 4]) for i in range(len(flags))]
        if not flags or flags != expected or (records is not None and
                                               (current != records or markers != len(flags))):
            raise ValueError("policy or position mismatch")
        markers, records = len(flags), current
    offset = shared = checked = 0
    results = []
    groups = [(True, "long.json")]
    if not long_only:
        groups.insert(0, (False, "diverse.json"))
    for long, name in groups:
        replies = phases(root / name)
        if len(replies) != 2*len(corpus(long)):
            raise ValueError("wrong pair count")
        arms = [[], []]
        for case, a, b in zip(corpus(long), replies[::2], replies[1::2]):
            ids = None
            for reply in (a, b):
                arm = (0, 1, 1, 0)[offset % 4]
                arms[arm].append(reply)
                path = [records.pop((offset, i)) for i in range(reply["engine"]["decode_steps"])]
                prefix = []
                for step in path:
                    depth = decide(prefix, step) if arm else step.selected
                    if depth >= 0 and depth + 1 != step.rows:
                        raise ValueError(f"wrong decision at {case} offset {len(prefix)}")
                    if case in reference:
                        full = reference[case][len(prefix)]
                        if (step.ids, step.confidence, step.gaps) != (full.ids, full.confidence, full.gaps):
                            raise ValueError(f"counterfactual differs at {case} offset {len(prefix)}")
                        shared += 1
                    checked += 1
                    prefix.extend(step.emitted)
                seq = reconcile(case, reply, path, False, check_choice=not arm)
                if ids is not None and seq != ids:
                    raise ValueError("changed committed tokens")
                ids = seq
                offset += 1
        results.append(match(*arms, long))
    if records or offset != markers:
        raise ValueError("extra positions or policy labels")
    print(f"Verified {checked} decisions per rank, including {shared} replayed positions")
    return results


def width_time(reply):
    # Each attempt at position d pays for one more row. Count that
    # marginal cost even when a previous draft was already wrong.
    _, _, _, _, steps, _, _, attempts, _ = summary([reply])
    return steps*COST[0] + sum(n*(COST[d+1]-COST[d]) for d, n in enumerate(attempts))


def check(args):
    reference = {key: full for key, _, full, _ in load(args.reference)}
    groups = check_groups(args.root, reference)
    if args.repeat_long:
        repeat, = check_groups(args.repeat_long, reference, long_only=True)
        for (case, a, b), (key, c, d) in zip(groups[-1], repeat, strict=True):
            if (case != key or signature(a)[3:] != signature(c)[3:]
                    or signature(b)[3:] != signature(d)[3:]):
                raise ValueError("changed prompt or reply in reverse order")
        groups[-1].extend(repeat)
    for pairs in groups:
        report(pairs)
        for budget in sorted({key[2] for key, _, _ in pairs}):
            replies = [(a, b) for key, a, b in pairs if key[2] == budget]
            print("Budget", budget, "Previous and candidate ms at fixed width costs",
                  *(round(sum(map(width_time, arm)), 2) for arm in zip(*replies)))
        for key, a, b in pairs:
            if key[2] > 64:
                print(key, *(f"{p['engine']['decode_steps']} {p['engine']['tokens_per_s']:.2f}"
                              for p in (a, b)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    training = commands.add_parser("train")
    training.add_argument("root", type=Path)
    training.set_defaults(action=train)
    live = commands.add_parser("check")
    live.add_argument("root", type=Path)
    live.add_argument("reference", type=Path)
    live.add_argument("--repeat-long", type=Path, help="fresh boot with long pairs in reverse order")
    live.set_defaults(action=check)
    args = parser.parse_args()
    args.action(args)
