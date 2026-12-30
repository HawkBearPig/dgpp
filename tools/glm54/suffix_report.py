"""Summarize the suffix experiments using the same per-session target sets."""

import argparse
import json
from pathlib import Path

import numpy as np


def load(path):
    return json.loads(path.read_text())


def report(root, inventory):
    suffix = load(root / "suffix.json")
    info = inventory["total"]
    roles = ["observation", "assistant"]
    original = {
        role: load(root / "context-comparison" / f"full-{role}.json")["rows"]
        for role in roles
    }
    results = {}
    for start in [3, 26, 34, 42, 50, 54, 58, 62, 66, 70, 74, 77]:
        n = 78 - start
        assert info["routed_elements"] % 75 == 0
        size = (
            info["native_bytes"]
            + (info["trellis_bytes"] + info["aux_bytes"]) * n // 75
            + 2 * info["routed_elements"] * (75 - n) // 75
        )
        result = {"weight_gib": size / 2**30}
        for role in roles:
            ref = original[role]
            if start == 3:
                sums = [x["sums"] for x in ref]
            elif start < 54:
                values = load(root / f"loop-{start}-{role}.json")["rows"]
                assert all(
                    (a["kind"], a["length"]) == (b["kind"], b["length"])
                    for a, b in zip(values, ref, strict=True)
                )
                sums = [x["sums"] for x in values]
            else:
                sums = suffix[str(start)][role]
            a = np.asarray(sums)
            raw = np.asarray([x["sums"] for x in ref])
            np.testing.assert_array_equal(raw[:, 0], a[:, 0])
            np.testing.assert_allclose(raw[:, 3], a[:, 3], rtol=1e-6, atol=1e-5)
            count, kl, agree, p, q = a.sum(0)
            draws = np.random.default_rng(54).integers(0, len(a), size=(10000, len(a)))
            total = a[draws].sum(1)
            result[role] = {
                "count": int(count),
                "kl": kl / count,
                "agreement": agree / count,
                "ppl_bf16": np.exp(p / count),
                "ppl": np.exp(q / count),
                "interval": np.quantile(
                    total[:, 1] / total[:, 0], [0.025, 0.975]
                ).tolist(),
                "worst_window_kl": float(max(a[:, 1] / a[:, 0])),
            }
        results[start] = result
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("inventory", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(report(args.root, load(args.inventory)), indent=2, allow_nan=False)
    )
