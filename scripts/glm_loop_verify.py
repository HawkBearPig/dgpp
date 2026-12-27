#!/usr/bin/env python3
"""Estimate TP4 GLM-5.4 verification work from single-sequence prefill traces."""
import argparse
import math
from pathlib import Path

from glm_loop_trace import weight_bytes

# Red Hat / Inferact GLM-5.4-DFlash2 per-position acceptance, seven proposals.
SURVIVAL = {
    "coding": (.8709, .7497, .6459, .5601, .4854, .4212, .3680),
    "reasoning": (.8240, .6585, .5230, .4134, .3292, .2594, .2049),
    "chat": (.7884, .6023, .4598, .3529, .2755, .2165, .1719),
}
VISITS, K = 103, 8
GIB = 2**30


def read_chunk(line, tail):
    rows, *ids = map(int, line.split())
    if rows < tail or len(ids) != VISITS * rows * K:
        raise ValueError("expected a complete single-sequence chunk with enough rows")
    if min(ids) < 0 or max(ids) >= 256:
        raise ValueError("expert ID out of range")
    visits = []
    for end in range(rows * K, len(ids) + 1, rows * K):
        visit = [set(ids[i:i + K]) for i in range(end - tail * K, end, K)]
        if any(len(s) != K for s in visit):
            raise ValueError("duplicate route within one row")
        visits.append(visit)
    return visits


def unions(chunks, width):
    # Keep each visit separate even where two visits share the same weights.
    total = windows = 0
    for chunk in chunks:
        count = len(chunk[0]) - width + 1
        windows += count
        for visit in chunk:
            for start in range(count):
                total += len(set.union(*visit[start:start + width]))
    return total / (windows * VISITS)


def draft_bytes(bits, vocab):
    """One full draft block and one feature update under the TP4 loader layout."""
    h, layers, q, kv, inter = 6144, 5, 1536, 192, 3072
    block = layers * h * (2 * q + 2 * kv + 3 * inter)
    # Replicated BF16 feature projection, dynamic convolution projections
    # and selector. Context K/V also run separately from query-block QKV.
    replicated = 5 * h * h + layers * 2 * 1536 * h + 256 * h
    context = layers * 2 * kv * h
    return block * bits // 8 + (replicated + context + vocab // 4 * h) * 2


def report(chunks, survival, rate, split, draft):
    print("rows experts/visit routed_GiB target_GiB routed_GFLOP E[tokens] ms_budget GB/s_min")
    for width in range(1, 9):
        experts = unions(chunks, width)
        weights = weight_bytes(split or width == 1, 6)
        routed = weights.pop("EXL3 top eight") * experts / K
        target = sum(weights.values()) + routed
        # Active gate, up and down multiply-adds. Reuse saves reads only.
        math_g = 2 * width * VISITS * K * 3 * 6144 * 512 / 1e9
        emitted = 1 + sum(survival[:width - 1])
        seconds = emitted / rate
        traffic = target + (draft * GIB if width > 1 else 0)
        print(f"{width:4} {experts:13.2f} {routed/GIB:10.3f} {target/GIB:10.3f}"
              f" {math_g:12.2f} {emitted:9.3f} {seconds*1000:9.2f} {traffic/seconds/1e9:8.1f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("routes", type=Path)
    ap.add_argument("--tail", type=int, required=True, help="generated rows per selected chunk")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--scenario", choices=SURVIVAL, default="coding")
    group.add_argument("--survival", type=float, nargs=7, help="P(accepted >= i), i=1..7")
    ap.add_argument("--rate", type=float, default=30)
    ap.add_argument("--split", action="store_true", help="use multirow QKV-A sharding")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--draft-bits", choices=[8, 16], type=int)
    ap.add_argument("--draft-vocab", type=int, default=154880, help="proposal rows only, evenly sharded")
    group.add_argument("--draft-gib", type=float, default=0, help="additional reads per speculative step per rank")
    args = ap.parse_args()
    survival = args.survival or SURVIVAL[args.scenario]
    if not all(0 <= b <= a <= 1 for a, b in zip(survival, survival[1:])):
        ap.error("expected nonincreasing survival probabilities in [0, 1]")
    if (args.tail < 8 or not 0 < args.rate < math.inf or not 0 <= args.draft_gib < math.inf):
        ap.error("need tail >= 8, positive finite rate and nonnegative finite draft GiB")
    if args.draft_vocab != 154880 and args.draft_bits is None:
        ap.error("--draft-vocab requires --draft-bits")
    if not 16 <= args.draft_vocab <= 154880 or args.draft_vocab % 4:
        ap.error("draft vocabulary must fit and shard evenly")
    if args.draft_bits:
        args.draft_gib = draft_bytes(args.draft_bits, args.draft_vocab) / GIB
    with args.routes.open() as f:
        chunks = [read_chunk(line, args.tail) for line in f]
    if not chunks:
        ap.error("no chunks")
    print(f"{len(chunks)} chunks x {args.tail} rows. Ideal matrix reuse, no KV or scratch traffic.")
    print(f"Speculative steps add {args.draft_gib:.3f} draft GiB to bandwidth budget only.")
    report(chunks, survival, args.rate, args.split, args.draft_gib)


if __name__ == "__main__":
    main()
