#!/usr/bin/env python3
"""Offline, greedy-only suffix decisions on recorded GLM verification blocks.

A pass with r rows has r-1 proposals. The anchor is always required. All
rows through the chosen cutoff use the original target and all eight experts.
Dropping a suffix may forgo accepted tokens and changes future anchors.
"""
import argparse
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HEADER = struct.Struct("<4iq7f")
VISITS = 103
K = 8
EXPERT_BYTES = 3 * 6144 * 512 // 2


@dataclass
class Pass:
    pos: int
    accepted: int
    logits: np.ndarray
    ids: np.ndarray
    weights: np.ndarray

    @property
    def rows(self):
        return self.ids.shape[1]


def read(path, begin=0, end=None):
    size = path.stat().st_size
    if end is None:
        end = size
    if not 0 <= begin < end <= size:
        raise ValueError("need a nonempty range inside the trace")
    with path.open("rb") as f:
        f.seek(begin)
        while f.tell() < end:
            header = f.read(HEADER.size)
            if len(header) != HEADER.size:
                raise ValueError("short verification header")
            r, accepted, visits, k, pos, *logits = HEADER.unpack(header)
            if (visits, k) != (VISITS, K) or not 1 <= accepted <= r <= 8 or r < 2 or pos < 0:
                raise ValueError("invalid verification header")
            n = visits * r * k * 8
            b = f.read(n)
            if len(b) != n or f.tell() > end:
                raise ValueError("incomplete verification pass")
            raw = np.frombuffer(b, dtype="<i4").reshape(visits, 2, r, k)
            ids, weights = raw[:, 0], raw[:, 1].view("<f4")
            if ids.min() < 0 or ids.max() >= 256 or (np.diff(ids, axis=2) <= 0).any():
                raise ValueError("expected sorted unique expert IDs")
            if not np.isfinite(logits).all() or not np.isfinite(weights).all() or weights.min() < 0:
                raise ValueError("invalid confidence or routing weight")
            yield Pass(pos, accepted, np.asarray(logits[:r-1]), ids, weights)


def new_experts(ids):
    """First-use mask within each visit. Shared weights count once."""
    fresh = np.empty_like(ids, dtype=bool)
    seen = np.zeros((len(ids), 256), dtype=bool)
    visit = np.arange(len(ids))[:, None]
    for i in range(ids.shape[1]):
        index = visit, ids[:, i]
        fresh[:, i] = ~seen[index]
        seen[index] = True
    return fresh


def features(p, fresh, early):
    # Each row predicts whether this entire prefix will be committed.
    # No later visit, target logits, or verdict is visible to the predictor.
    q = 1 / (1 + np.exp(-p.logits))
    x = [np.cumprod(q), q, np.minimum.accumulate(q), np.arange(1, p.rows) / 7]
    if early:
        ids, w = p.ids[:early], p.weights[:early].astype(float)
        w /= np.maximum(w.sum(-1, keepdims=True), 1e-12)
        prev = (ids[:, 1:, :, None] == ids[:, :-1, None, :]).any(-1)
        x += [fresh[:early, 1:].mean((0, 2)), prev.mean((0, 2)),
              (prev * w[:, 1:]).sum(-1).mean(0), w[:, 1:].max(-1).mean(0),
              (w[:, 1:]**2).sum(-1).mean(0)]
    return np.stack(x, axis=1)


def fit(x, y):
    # Ridge-regularized logistic regression. Fit all normalization on train.
    mean, scale = x.mean(0), x.std(0).clip(min=1e-6)

    def design(z):
        return np.column_stack([np.ones(len(z)), (z - mean) / scale])

    a = design(x)
    beta = np.zeros(a.shape[1])
    penalty = np.diag([0.] + [10.] * x.shape[1])
    for _ in range(20):
        prob = 1 / (1 + np.exp(-np.clip(a @ beta, -30, 30)))
        h = a.T @ ((prob * (1 - prob))[:, None] * a) + penalty
        delta = np.linalg.solve(h, a.T @ (prob - y) + penalty @ beta)
        beta -= delta
        if np.linalg.norm(delta) < 1e-7:
            break
    return lambda z: 1 / (1 + np.exp(-np.clip(design(z) @ beta, -30, 30)))


def choose(prob, cost, token_ms):
    # The already processed visits are sunk. A one-row prefix is legal.
    gain = prob * token_ms - cost
    return 1 + int(np.argmax(np.r_[0., np.cumsum(gain)]))


def addresses(test):
    """Upper bound on useful prefetched matrices, before eviction or contention."""
    # A 1.5 MiB gate plane is useful only if this expert appears anywhere
    # in the corresponding visit. Deduplicate over verification rows.
    sources = ("previous_token", "first_visit", "first_visit_sorted_top8")
    total = np.zeros((len(sources), 4, 3), dtype=np.int64)
    early_hits = np.zeros(total.shape[:2], dtype=np.int64)

    def add(which, forecast, actual):
        mask = np.zeros((len(actual), 256), dtype=bool)
        v = np.arange(len(actual))[:, None]
        mask[v, actual.reshape(len(actual), -1)] = True
        # Gate/up is dispatched in ascending expert order. Six experts
        # occupy 18 MiB per rank. This is a locality proxy, not a cache model.
        early = mask & (np.cumsum(mask, axis=1) <= 6)
        for j, k in enumerate((1, 2, 4, 8)):
            pred = forecast[:, :k]
            early_hits[which, j] += early[v, pred].sum()
            total[which, j] += [mask[v, pred].sum(), pred.size, mask.sum()]

    last = None
    for p in test:
        if last is not None and last.pos + last.accepted == p.pos:
            row = last.accepted - 1
            order = np.argsort(-last.weights[:, row], axis=-1)
            add(0, np.take_along_axis(last.ids[:, row], order, axis=-1), p.ids)
        # 3 dense visits before routed layers. Physical 26..53 then repeat.
        score = np.zeros((28, 256))
        np.add.at(score, (np.arange(28)[:, None, None], p.ids[23:51]), p.weights[23:51])
        top = np.argsort(-score, axis=-1)[:, :8]
        add(1, top, p.ids[51:79])
        add(2, np.sort(top, axis=-1), p.ids[51:79])
        last = p
    for source, stats, hits in zip(sources, total, early_hits):
        for k, (hit, count, needed), early in zip((1, 2, 4, 8), stats, hits):
            if count:
                print(f"{source} k={k} precision={hit/count:.4f} coverage={hit/needed:.4f}"
                      f" extra_reads={(count-hit)/needed:.4f} first_six={early/count:.4f}")
    return total


def evaluate(train, test, token_ms, bandwidth):
    expert_ms = EXPERT_BYTES / (bandwidth * 1e6)
    data = [(p, new_experts(p.ids)) for p in train + test]
    a, b = data[:len(train)], data[len(train):]
    labels = lambda batch: np.concatenate([np.arange(1, p.rows) < p.accepted for p, _ in batch])
    y_train, y_test = labels(a), labels(b)
    committed = sum(p.accepted for p in test)
    rows = sum(p.rows for p in test)
    reads = sum(f.sum() for p, f in b)
    print(f"train={len(a)} test={len(b)} rows={rows} committed={committed} unique={reads}")
    print(f"routed GB/pass/rank={reads * EXPERT_BYTES / 1e9 / len(b):.3f}")
    addresses(test)
    print("method visits brier shortened cut_rows lost saved_reads_pct saved_ms/pass net_ms/pass")

    def report(name, early, cuts, prob=None):
        saved = sum(f[early:, cut:].sum() for (_, f), cut in zip(b, cuts))
        lost = sum(max(0, p.accepted - cut) for p, cut in zip(test, cuts))
        cut_rows = rows - sum(cuts)
        shorter = sum(cut < p.rows for p, cut in zip(test, cuts))
        ms = saved * expert_ms
        score = "-" if prob is None else f"{np.mean((prob-y_test)**2):.4f}"
        print(f"{name} {early} {score} {shorter} {cut_rows} {lost} {100*saved/reads:.3f} "
              f"{ms/len(b):.3f} {(ms-lost*token_ms)/len(b):.3f}")

    # Compare the same decisions with and without the router information.
    # The projection of future reads uses only training data, by row index.
    for early in (0, 4, 8, 16, 32, 64):
        report("oracle", early, [p.accepted for p in test])
        by_row = [np.mean([f[early:, i].sum() for p, f in a if p.rows > i])
                  for i in range(1, 8)]
        if not np.isfinite(by_row).all():
            raise ValueError("training requires at least one full verification block")
        for routes in ([False, True] if early else [False]):
            x = lambda batch: np.concatenate([features(p, f, early if routes else 0) for p, f in batch])
            prob = fit(x(a), y_train)(x(b))
            cuts, offset = [], 0
            for p in test:
                n = p.rows - 1
                cuts.append(choose(prob[offset:offset+n], np.asarray(by_row[:n]) * expert_ms, token_ms))
                offset += n
            report("router" if routes else "confidence", early, cuts, prob)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("trace", type=Path)
    ap.add_argument("--begin", type=int, default=0)
    ap.add_argument("--split", type=int, required=True, help="byte offset of first test pass")
    ap.add_argument("--end", type=int)
    ap.add_argument("--bandwidth", type=float, default=230., help="logical GB/s per rank")
    ap.add_argument("--token-ms", type=float, default=32., help="estimated cost to replace a lost token")
    args = ap.parse_args()
    if not 0 < args.bandwidth < np.inf or not 0 < args.token_ms < np.inf:
        ap.error("need positive finite bandwidth and token cost")
    evaluate(list(read(args.trace, args.begin, args.split)),
             list(read(args.trace, args.split, args.end)), args.token_ms, args.bandwidth)


if __name__ == "__main__":
    main()
