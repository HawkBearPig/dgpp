#!/usr/bin/env python3
"""Whole-pass counterfactuals for single-request Xylolabs TP4 verification.

Use a graph-node SQLite export and the matching DGPP_GLM_VERIFY_ROUTES
file. These are costs on recorded paths, not simulated generations.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sqlite3
from statistics import mean

import numpy as np

from glm_loop_predict import features, fit, read, VISITS
from glm_loop_profile import align, partition, steps, xylo_widths

EXPERT_BYTES = np.array([6144 * 512 * (2 * g + d) / 8 for g, d in xylo_widths()])


def placement(ids, groups):
    """Critical rank code bytes, with whole experts assigned by ID modulo groups.

    Each group tensor-shards its experts across 4/groups ranks. Charge
    the busiest group per visit. Ignore token transfers and assume equal
    bandwidth per rank, making this favorable to expert parallelism.
    """
    if groups not in (1, 2, 4):
        raise ValueError("expected 1, 2 or 4 expert groups")
    mask = np.zeros((VISITS, 256), dtype=bool)
    mask[np.arange(VISITS)[:, None, None], ids] = True
    loads = mask.reshape(VISITS, -1, groups).sum(axis=1)
    # All experts of one visit have the same size.
    return (groups * loads.max(axis=1)) @ EXPERT_BYTES


def narrower(p, probability, ns, token_ns):
    """Choose a prefix before verification, using only the current draft."""
    survival = np.concatenate(([1.], np.minimum.accumulate(probability)))
    if len(survival) != p.rows:
        raise ValueError("need a survival probability for each proposal")
    return max(range(2, p.rows + 1, 2), key=lambda w: token_ns * survival[:w].sum() - ns[w])


def leaf_position(probability):
    """Trade the last row for one sibling if its expected benefit exceeds its cost.

    This deliberately assumes the replacement always has the right token
    at the predicted failure position. No target verdict enters the choice.
    """
    survival = np.minimum.accumulate(probability)
    failure = -np.diff(np.r_[1., survival])
    best = int(np.argmax(failure))
    return best + 1 if failure[best] > survival[-1] else None


def evaluate_policy(path, split, ns):
    """Train on disjoint prompts. Hold subsequent anchors fixed when scoring cuts."""
    train, test = [], []
    for i, p in enumerate(read(path)):
        (train if i < split else test).append(p)
    if not train or not test or test[0].pos == train[-1].pos + train[-1].accepted:
        raise ValueError("split must separate complete prompt groups")
    x = np.concatenate([features(p, None, 0) for p in train])
    y = np.concatenate([np.arange(1, p.rows) < p.accepted for p in train])
    predict = fit(x, y.astype(float))
    token_ns = sum(ns[p.rows] for p in train) / sum(p.accepted for p in train)
    original = sum(ns[p.rows] for p in test)
    tokens = sum(p.accepted for p in test)
    for mode in ("raw", "fitted", "perfect"):
        cost, lost, shorter = 0, 0, 0
        leaves, hits, sacrificed = 0, 0, 0
        for p in test:
            x = features(p, None, 0)
            if mode == "perfect":
                w = 2 * ((p.accepted + 1) // 2)
            else:
                prob = x[:, 0] if mode == "raw" else predict(x)
                w = narrower(p, prob, ns, token_ns)
                position = leaf_position(prob)
                if position is not None:
                    leaves += 1
                    hits += int(p.accepted == position)
                    sacrificed += int(p.accepted == p.rows)
            cost += ns[w]
            lost += max(0, p.accepted - w)
            shorter += int(w < p.rows)
        gain = (tokens - lost) / tokens * original / cost - 1
        print(f"{mode}  {shorter}/{len(test)} shortened, {lost}/{tokens} lost commits, "
              f"{100*gain:+.2f}% modeled rate change on held-out anchors")

        if mode != "perfect":
            print(f"  ideal sibling at predicted position: {leaves} branches, {hits} hits, "
                  f"{sacrificed} sacrificed, {100*(hits-sacrificed)/tokens:+.2f}% commits")


def phases(batch, stop):
    """Commit to draft publication, then target prefix, both visits and tail."""
    publish = [b for _, b, name, _ in batch if name == "publish_drafts_kernel"]
    gates = [a for a, _, name, _ in batch if name == "gate_rows"]
    blends = [a for a, _, name, _ in batch if name == "blend_rows"]
    if len(publish) != 1 or len(gates) != 2 or len(blends) != 2:
        raise ValueError("unexpected GLM loop markers")
    bounds = [batch[0][0], publish[0], gates[0], gates[1], blends[1], stop]
    if sorted(bounds) != bounds or not gates[0] <= blends[0] <= gates[1]:
        raise ValueError("unordered GLM loop markers")
    return np.diff(bounds)


def target_collectives(batch):
    """TP4 split-QKV only. The first and last exchanges serve embedding and sampling."""
    start = next(i for i, row in enumerate(batch) if row[2] == "publish_drafts_kernel")
    elapsed = [end - begin for begin, end, name, _ in batch[start:] if name.startswith("bus_allreduce")]
    if len(elapsed) != 2 + 106 * 3:
        raise ValueError("expected 320 target collectives for GLM-5.4 split QKV-A")
    return np.array(elapsed[1:-1]).reshape(106, 3).sum(axis=0)


def analyze(db, routes, panel=None, split=None):
    widths, selected = [], {}
    durations = defaultdict(list)
    by_width = defaultdict(Counter)
    stage_times = defaultdict(list)
    query = """SELECT k.start, k.end, s.value, k.gridY
               FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
               ORDER BY k.start"""
    for r, batch, stop in steps(db.execute(query), widths):
        costs = partition(batch, stop)
        stage_times[r].append(np.r_[phases(batch, stop), target_collectives(batch)])
        durations[r].append(sum(costs.values()))
        by_width[r].update(costs)
        selected[len(widths) - 1] = costs
    if not selected:
        raise ValueError("no complete verification passes")
    offset = align(widths, [p.rows for p in read(routes)])
    if split is not None:
        if not panel or set(durations) != {2, 4, 6, 8}:
            raise ValueError("policy replay requires --panel and timing for all four graph widths")
        evaluate_policy(panel, split, {r: mean(d) for r, d in durations.items()})
    phase_means = {r: np.mean(values, axis=0) for r, values in stage_times.items()}
    if panel:
        avg = {r: {k: t / len(durations[r]) for k, t in costs.items()} for r, costs in by_width.items()}
        return replay(((p, avg[p.rows]) for p in read(panel)), phase_means)
    records = ((p, selected[i - offset]) for i, p in enumerate(read(routes)) if i - offset in selected)
    return replay(records, phase_means)


def replay(records, phase_means=None):
    total, durations = Counter(), defaultdict(list)
    cuts = Counter()
    for p, costs in records:
        if p.rows not in (2, 4, 6, 8):
            raise ValueError("unexpected verification width")
        # The anchor and every matching draft have to be processed. Rounding
        # up to an available width preserves the last target distribution.
        cut = 2 * ((p.accepted + 1) // 2)
        cuts[cut] += 1
        if phase_means is not None:
            names = ("draft", "prefix", "loop1", "loop2", "tail", "qkv", "attention", "ffn")
            for key, t in zip(names, phase_means[p.rows], strict=True):
                total[key] += t
        durations[p.rows].append(sum(costs.values()))
        # With one leaf alternative, keep the same width by replacing
        # the final proposal. If the full chain matched, lose one token.
        # A perfect leaf can rescue at most one token on a short prefix.
        total["full"] += p.accepted == p.rows
        total["passes"] += 1
        total.update(rows=p.rows, committed=p.accepted, short=p.accepted < p.rows,
                     wall=sum(costs.values()),
                     trimmed=p.rows - cut,
                     comm=sum(t for k, t in costs.items() if k.startswith("bus_allreduce")),
                     experts=sum(t for k, t in costs.items() if k.startswith("exl3_moe_slot_")),
                     useful=placement(p.ids[:, :p.accepted], 1),
                     rounded=placement(p.ids[:, :cut], 1))
        for groups in (1, 2, 4):
            total[groups] += placement(p.ids, groups)
    total["routed"] = total[1]
    for width, count in cuts.items():
        if not durations[width]:
            raise ValueError(f"missing {width}-row timing in trace")
        total["oracle"] += count * mean(durations[width])
    return total["passes"], total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("routes", type=Path)
    parser.add_argument("--panel", type=Path, help="apply mean costs by width to a separate routes file")
    parser.add_argument("--train-passes", type=int, help="training prefix ending at a prompt boundary in --panel")
    args = parser.parse_args()
    with sqlite3.connect(args.trace.resolve().as_uri() + "?mode=ro", uri=True) as db:
        count, t = analyze(db, args.routes, args.panel, args.train_passes)
    if args.panel:
        print("Modeled from a separate trace using mean cost by width")
    if not count:
        parser.error("empty panel")
    print(f"{count} passes, {t['rows']} rows, {t['committed']} committed, {t['short']} short prefixes")
    print(f"Unique routed codes per committed token per rank {t['routed']/t['committed']/2**30:.3f} GiB")
    for key in ("useful", "rounded"):
        print(f"Routed code savings ({key}) {100*(1-t[key]/t['routed']):.2f}%")
    print(f"Perfect prefix knowledge, even widths: {t['trimmed']} fewer rows, "
          f"{100*(1-t['oracle']/t['wall']):.2f}% lower modeled pass time")
    print(f"Perfect one-token fallback replacing the last proposal on every pass: "
          f"at most {t['short'] - t['full']:+d} net tokens on these anchors")
    for key in ("draft", "prefix", "loop1", "loop2", "tail"):
        print(f"{key}  {t[key]/count/1e6:.2f} ms/pass  {100*t[key]/t['wall']:.2f}%")
    print("Mean raw target collective ms/pass (subsets of wall time)")
    for key in ("qkv", "attention", "ffn"):
        print(f"{key} {t[key]/count/1e6:.2f}")
    for key in ("comm", "experts"):
        print(f"{key} share {100*t[key]/t['wall']:.2f}%")
    for g in (2, 4):
        print(f"EP{g} TP{4//g} busiest rank vs TP4 routed bytes {t[g]/t[1]:.3f}x")


if __name__ == "__main__":
    main()
