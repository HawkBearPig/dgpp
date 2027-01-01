#!/usr/bin/env python3
"""Compare matching greedy timed_load JSON files, one row per repetition.

Decode tokens/s = 1000 * live requests/step * emitted tokens/live request-row
                  / milliseconds per step.
Each live request contributes one anchor plus the drafts actually verified.
This counts logical verifier rows. A CUDA graph can also carry padding.
Update gaps measure visible client output, which can bundle several tokens.
"""
import argparse
import json
import math
from pathlib import Path


def percentile95(values):
    if not values:
        return None
    if not all(math.isfinite(v) and v >= 0 for v in values):
        raise ValueError("invalid client timing")
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def counters(phase):
    reqs = phase["requests"]
    e = phase["engine"]
    steps, anchors, tokens = e["decode_steps"], e["decode_rows"], e["decode_tokens"]
    ms = e["step_ms"]
    n = phase["concurrency"]
    if not (len(reqs) == n == e["prompts_prefilled"] and 0 < steps <= anchors <= n * steps
            and 0 < tokens == sum(r["tokens"] - 1 for r in reqs) and math.isfinite(ms) and ms > 0):
        raise ValueError("inconsistent decode counters")
    if not math.isclose(e["tokens_per_s"], 1000 * tokens / ms):
        raise ValueError("inconsistent decode rate")
    if any(r["status"] != 200 or r["tokens"] != r["usage"]["completion_tokens"] for r in reqs):
        raise ValueError("incomplete request or usage")
    if max(r["t0"] for r in reqs) >= min(r["end"] for r in reqs):
        raise ValueError("requests did not reach the stated concurrency")

    spec = e.get("spec_decode")
    if not spec:
        raise ValueError("comparison needs the speculative decode counters")
    attempts, accepts = spec["attempts"], spec["accepts"]
    if not attempts or len(attempts) != len(accepts):
        raise ValueError("missing draft counts")
    prev_a = prev_b = anchors
    for a, b in zip(attempts, accepts):
        if not (type(a) is int and type(b) is int and 0 <= b <= a <= prev_a and b <= prev_b):
            raise ValueError("inconsistent draft counts")
        prev_a, prev_b = a, b
    # The server can stop partway through the last accepted block.
    surplus = anchors + sum(accepts) - tokens
    if not 0 <= surplus <= n * len(attempts):
        raise ValueError("verdicts do not account for the emitted tokens")
    return dict(steps=steps, ms_per_step=ms / steps, live_per_step=anchors / steps,
                tokens_per_live_row=tokens / anchors, tokens_per_step=tokens / steps,
                verified_rows_per_token=(anchors + sum(attempts)) / tokens,
                accepted=sum(accepts), attempted=sum(attempts), surplus=surplus,
                decode_tps=1000 * tokens / ms, wall_tps=phase["metrics"]["wall_tokens_per_s"],
                first_p95_ms=percentile95([1000 * (r["first"] - r["t0"]) for r in reqs]),
                gap_p95_ms=percentile95([v for r in reqs for v in r["update_gaps_ms"]]))


def identity(phase):
    return (phase["class"], phase["concurrency"],
            [(r["prompt_sha256"], r["usage"]["prompt_tokens"], r["tokens"],
              r["finish"], r["text"]) for r in phase["requests"]])


def compare(reference, candidate):
    for key in ("model", "temperature", "thinking", "max_tokens"):
        if reference[key] != candidate[key]:
            raise ValueError(f"different {key}")
    if reference["temperature"] != 0:
        raise ValueError("comparison requires greedy requests")
    rows = []
    for a, b in zip(reference["phases"], candidate["phases"], strict=True):
        if identity(a) != identity(b):
            raise ValueError(f"phase {len(rows) + 1} has different inputs or outputs")
        before, after = counters(a), counters(b)
        rows.append(dict(workload=a["class"], concurrency=a["concurrency"],
                         baseline=before, candidate=after,
                         gain_pct=100 * (after["decode_tps"] / before["decode_tps"] - 1)))
    if not rows:
        raise ValueError("no phases to compare")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    try:
        rows = compare(json.loads(args.reference.read_text()), json.loads(args.candidate.read_text()))
        print(json.dumps(rows, indent=2, allow_nan=False))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
