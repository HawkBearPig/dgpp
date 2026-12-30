"""Paired whole-window resampling for the two BF16 router interventions."""

import argparse
import json
from pathlib import Path

import numpy as np


def compute(root):
    result = {}
    for role in ["assistant", "observation"]:

        def read(prefix, role=role):
            return json.loads((root / f"{prefix}-{role}.json").read_text())["rows"]

        rows = read("context-comparison/full")
        keys = [(x["kind"], x["length"], x["sums"][0]) for x in rows]
        teacher = np.array([x["sums"][3] for x in rows])
        baseline = np.array([x["sums"][1] for x in rows])
        rng = np.random.default_rng(54)
        draws = rng.integers(len(rows), size=(10000, len(rows)))
        summary = {}
        for prefix in ["trace/split/membership", "trace/packed"]:
            candidate = read(prefix)
            assert [(x["kind"], x["length"], x["sums"][0]) for x in candidate] == keys
            assert np.array_equal(teacher, [x["sums"][3] for x in candidate])
            other = np.array([x["sums"][1] for x in candidate])
            diff = 1 - other[draws].sum(1) / baseline[draws].sum(1)
            summary[prefix] = {
                "kl_reduction": float(1 - other.sum() / baseline.sum()),
                "interval": np.quantile(diff, [0.025, 0.975]).tolist(),
                "windows_improved": int((baseline > other).sum()),
                "windows": len(rows),
            }
        result[role] = summary
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    print(json.dumps(compute(parser.parse_args().root), indent=2))
