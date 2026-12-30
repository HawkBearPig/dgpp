"""Paired, per-session comparisons on the layer 53 development intervention."""

import argparse
import json
from pathlib import Path

import numpy as np
from quality_report import summary


def paired(a, b):
    x, y = (np.array([r["sums"] for r in group], dtype=np.float64) for group in (a, b))
    if [(r["kind"], r["length"]) for r in a] != [(r["kind"], r["length"]) for r in b]:
        raise ValueError("Window mismatch")
    np.testing.assert_array_equal(x[:, 0], y[:, 0])
    np.testing.assert_allclose(x[:, 3], y[:, 3], rtol=1e-6)
    n = x[:, 0]
    diff = x[:, 1] - y[:, 1]
    draws = np.random.default_rng(54).integers(len(x), size=(10000, len(x)))
    ratios = diff[draws].sum(1) / n[draws].sum(1)
    return {
        "kl_delta": float(diff.sum() / n.sum()),
        "interval": np.quantile(ratios, [0.025, 0.975]).tolist(),
        "improved": int((diff < 0).sum()),
        "windows": len(n),
        "top1_delta": float((x[:, 2] - y[:, 2]).sum() / n.sum()),
    }


def summarize(root, role, tag):
    names = ["row-UU", "row-SS"]
    if tag == "native":
        names += ["BB", "BU", "BS", "UB", "UU", "SB", "SS", "RR", "AA", "XX", "row-BB"]
    data = {}
    stats = {}
    for arm in names:
        report = json.loads((root / f"{arm}-{tag}-{role}.json").read_text())
        records = report["rows"]
        data[arm] = records
        overall = summary(records)
        assert overall["tokens"] == {"observation": 12224, "assistant": 5633}[role]
        assert np.isclose(overall["kl"], report["all"]["kl"][0])
        stats[arm] = {
            "overall": overall,
            "kl_interval": report["all"]["kl"][1:],
            "swe": summary([r for r in records if r["kind"] == "swe"]),
        }
    contrasts = [("row-SS", "row-UU")]
    if tag == "native":
        assert stats["BB"]["overall"]["kl"] == 0
        assert stats["BB"]["overall"]["agreement"] == 1
        contrasts.extend(
            [
                ("SS", "UU"),
                ("SS", "RR"),
                ("SS", "AA"),
                ("SS", "XX"),
                ("SB", "UB"),
                ("BS", "BU"),
                ("SS", "SB"),
                ("UU", "UB"),
                ("SB", "BS"),
                ("UB", "BU"),
            ]
        )
    return {
        "arms": stats,
        "contrasts": {
            a + " minus " + b: paired(data[a], data[b]) for a, b in contrasts
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    results = {
        tag: {
            role: summarize(args.root, role, tag)
            for role in ("observation", "assistant")
        }
        for tag in ("native", "paired")
    }
    print(json.dumps(results, allow_nan=False, indent=2))
