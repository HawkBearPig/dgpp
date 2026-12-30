"""Check controls and report development outcomes of the layer 53 correction pilot."""

import argparse
import json
from pathlib import Path

import numpy as np
from distill_objective import ARMS
from quality_report import summary
from visit_report import paired


def read(path):
    return json.loads(path.read_text())


def report(root, role):
    count, swe = {"observation": (12224, 4170), "assistant": (5633, 157)}[role]
    control = read(root.parent / "visit53" / f"SS-native-{role}.json")["rows"]
    rows, arms = {}, {}
    for arm in ("B", "SS", *ARMS):
        raw = read(root / "dev" / f"{arm}-{role}.json")
        records = rows[arm] = raw["rows"]
        assert len(records) == 13
        overall = summary(records)
        assert overall["tokens"] == count
        subset = summary([r for r in records if r["kind"] == "swe"])
        assert subset["tokens"] == swe
        for key in ("kl", "agreement", "ppl", "ppl_bf16"):
            np.testing.assert_allclose(overall[key], raw["all"][key][0], rtol=1e-7)
        arms[arm] = {"overall": overall, "swe": subset}
        if arm == "B":
            assert overall["kl"] == 0 and overall["agreement"] == 1
        if arm == "SS":
            paired(records, control)
            np.testing.assert_allclose(
                [r["sums"] for r in records], [r["sums"] for r in control], rtol=1e-7
            )
    pairs = [(a, "SS") for a in ARMS] + [
        ("adapter", b) for b in ("joint", "first", "rollout", "clean")
    ]
    return {
        "arms": arms,
        "paired": {f"{a}-{b}": paired(rows[a], rows[b]) for a, b in pairs},
    }


def collect(root):
    result = {role: report(root, role) for role in ("observation", "assistant")}
    result["fit"] = {}
    for arm in ARMS:
        trials = read(root / f"{arm}-fit.json")
        assert [r["epoch"] for r in trials] == [1, 2, 3]
        result["fit"][arm] = min(trials, key=lambda r: r["objective"])
    drift = read(root / "dev/drift.json")
    for layer in ("26", "54", "77"):
        for role in ("assistant", "observation"):
            for arm, row in result[role]["arms"].items():
                d = drift[layer][arm]
                row[layer] = {
                    "misses": d["misses"][role],
                    "attention": d["attention"][role],
                }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    print(json.dumps(collect(parser.parse_args().root), indent=2, allow_nan=False))
