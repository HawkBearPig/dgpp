"""Report gate comparisons and calibration-selected expert upgrades separately."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from loop_math import MODES
from quality_report import summary


def pilot(root):
    data = {}
    for panel in ("pilot", "outer", "promote"):
        outcomes = json.loads((root / f"xy-{panel}" / "scores.json").read_text())
        for name, stats in outcomes.items():
            if name in data:
                for e, values in stats.items():
                    for role in ("observation", "assistant"):
                        np.testing.assert_allclose(
                            values[role], data[name][e][role], rtol=1e-6
                        )
            data[name] = stats
    for g in ("3.5", "4"):
        low, high = (data[g + "-" + d] for d in ("4", "5"))
        chosen = sorted(
            low, key=lambda e: high[e]["calibration_sse"] - low[e]["calibration_sse"]
        )[:4]
        data[g + "-mixed"] = {e: high[e] if e in chosen else low[e] for e in low}
    result = {}
    for name, stats in data.items():
        assert len(stats) == 8
        result[name] = {}
        for role in ("observation", "assistant"):
            n, loss, energy = map(
                sum, zip(*(values[role] for values in stats.values()), strict=True)
            )
            result[name][role] = {"routes": n, "relative_rms": math.sqrt(loss / energy)}
    return result


def shared(root):
    report = {}
    for i in (26, 53):
        records = json.loads((root / "xy-loop" / f"layer{i}.json").read_text())
        low, high = records["4-4"], records["4-5"]
        assert len(low) == 8 and all(set(rows) == set(low) for rows in records.values())
        # Choose before inspecting either visit's development errors.
        order = sorted(
            low, key=lambda e: high[e]["calibration_sse"] - low[e]["calibration_sse"]
        )
        records["4-mixed"] = {e: high[e] if e in order[:4] else low[e] for e in order}
        alternative = records["3.5-5"]
        best = sorted(
            low,
            key=lambda e: (
                high[e]["calibration_sse"] - alternative[e]["calibration_sse"]
            ),
        )
        records["mixed-5"] = {
            e: high[e] if e in best[:4] else alternative[e] for e in best
        }
        for visit in (1, 2):
            for role in ("observation", "assistant"):
                col = f"{visit}-{role}"
                row = {}
                for label, outcomes in records.items():
                    n, loss, total = map(
                        sum, zip(*(r[col] for r in outcomes.values()), strict=True)
                    )
                    assert all(r[col][0] == low[e][col][0] for e, r in outcomes.items())
                    row[label] = math.sqrt(loss / total) if total else None
                report[f"{i}-{col}"] = {"routes": n, "relative_rms": row}
    return report


def replay(root):
    result = {}
    for role in ("observation", "assistant"):
        reference = json.loads(
            (root / "streamed3" / f"matched-{role}.json").read_text()
        )["rows"]
        for weights in ("source", "packed"):
            for mode in MODES:
                for teacher in (
                    ("teacher", "paired")
                    if weights == "packed" and mode != "native"
                    else ("teacher",)
                ):
                    label = f"{weights}-{mode}-{teacher}-{role}"
                    data = json.loads(
                        (root / "precision" / (label + ".json")).read_text()
                    )
                    rows = data["rows"]
                    for a, b in zip(rows, reference, strict=True):
                        assert (a["kind"], a["length"], a["sums"][0]) == (
                            b["kind"],
                            b["length"],
                            b["sums"][0],
                        )
                        if teacher == "teacher":
                            np.testing.assert_allclose(
                                a["sums"][3], b["sums"][3], rtol=1e-6
                            )
                        if weights == "packed" and mode == "native":
                            np.testing.assert_allclose(
                                a["sums"], b["sums"], rtol=1e-6, atol=1e-6
                            )
                    stats = summary(rows)
                    report = {
                        "all": stats,
                        "swe": summary([r for r in rows if r["kind"] == "swe"]),
                        "kl_interval": data["all"]["kl"][1:],
                    }
                    if weights == "source" and mode == "native":
                        assert stats["agreement"] == 1 and abs(stats["kl"]) < 1e-7
                    if weights == "packed" and mode == "fp32" and teacher == "teacher":
                        base = np.array([r["sums"] for r in reference])
                        alt = np.array([r["sums"] for r in rows])
                        draws = np.random.default_rng(54).integers(
                            len(rows), size=(10000, len(rows))
                        )
                        delta = (alt[:, 1] - base[:, 1])[draws].sum(1) / base[:, 0][
                            draws
                        ].sum(1)
                        report["kl_change_interval"] = np.quantile(
                            delta, [0.025, 0.975]
                        ).tolist()
                    result[label] = report
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("audit", type=Path)
    parser.add_argument("--pilot-only", action="store_true")
    args = parser.parse_args()
    result = {"pilot": pilot(args.audit)}
    if (args.audit / "xy-loop/layer53.json").exists():
        result["shared"] = shared(args.audit)
    if not args.pilot_only:
        result["replay"] = replay(args.audit)
    print(json.dumps(result, indent=2, allow_nan=False))
