"""Evaluate propagation diagnostics and deployment candidates against distinct controls."""

import argparse
import json
from pathlib import Path

import numpy as np
from quality_report import summary
from spark_plan import GIB, estimate
from visit_report import paired

DIAGNOSTICS = ("attn", "router", "ids", "coeff", "both")
CANDIDATES = ("r8", "r16", "q6", "q8")


def budget(native):
    baseline = estimate(native, "balanced")
    # BF16 factor pairs of shape (2048, r) and (r, 6144), all 28 loop layers.
    # High-bit replacements retain the same EXL3 auxiliary tensors. Compare
    # promoting the narrower versus wider down projections first.
    changes = {}
    for rank in (8, 16):
        changes[f"r{rank}"] = 28 * 64 * (2048 + 6144) * rank * 2
    for bits in (6, 8):
        for per_rank in (1, 2, 4, 8, 64):
            for source, low in [
                ("4first", min(32, per_rank)),
                ("5first", max(0, per_rank - 32)),
            ]:
                units = low * (3 * bits - 12) + (per_rank - low) * (3 * bits - 13)
                changes[f"q{bits}x{4 * per_rank}-{source}"] = (
                    28 * units * 6144 * 2048 // 8
                )
    result = {}
    for label, extra in changes.items():
        margin = baseline["rank_slack_gib"] - extra / GIB
        result[label] = {
            "extra_gib_per_spark": extra / GIB,
            "rank_gib": baseline["rank_gib"] + extra / GIB,
            "margin_gib": margin,
            "fits": margin >= 0,
        }
    return result


def report(root, role):
    def read(name):
        return json.loads((root / f"{name}-{role}.json").read_text())["rows"]

    rows = {name: read(name) for name in ("B", "S", "SS", *DIAGNOSTICS, *CANDIDATES)}
    for name, old in [("B", "BB"), ("S", "SB"), ("SS", "SS")]:
        original = json.loads(
            (root.parent / "visit53" / f"{old}-native-{role}.json").read_text()
        )["rows"]
        np.testing.assert_allclose(
            [r["sums"] for r in rows[name]],
            [r["sums"] for r in original],
            rtol=1e-6,
            atol=1e-6,
        )
    result = {}
    for name, records in rows.items():
        stats = summary(records)
        if stats["tokens"] != {"observation": 12224, "assistant": 5633}[role]:
            raise ValueError("Changed targets")
        item = {
            "all": stats,
            "swe": summary([r for r in records if r["kind"] == "swe"]),
        }
        if name in (*DIAGNOSTICS, *CANDIDATES):
            reference = "S" if name in DIAGNOSTICS else "SS"
            item["control"] = reference
            item["change"] = paired(records, rows[reference])
        result[name] = item
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("verified", type=Path)
    args = parser.parse_args()
    native = json.loads((args.verified / "spark-plans.json").read_text())["native"]
    root = args.verified / "audit" / "prop53"
    data = {role: report(root, role) for role in ("observation", "assistant")}
    data["budget"] = budget(native)
    print(json.dumps(data, indent=2, allow_nan=False))
