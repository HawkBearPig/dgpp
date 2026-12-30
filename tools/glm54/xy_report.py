"""Matched full-model metrics and window-level uncertainty on both benchmark designs."""

import argparse
import json
from pathlib import Path

import numpy as np
from quality_report import summary
from visit_report import paired


def report(root, task):
    out = {}
    names = (
        [
            "common-assistant",
            "common-observation",
            "common-calls",
            "common-all",
            "matched-assistant",
            "matched-observation",
        ]
        if task == "dev"
        else ["reply", "wiki", "korean-code", "chat"]
    )
    for name in names:
        rows = {}
        for arm in ["ours", "xy"]:
            report = json.loads((root / f"{arm}-{task}" / f"{name}.json").read_text())
            rows[arm] = report["rows"]
            metrics = summary(rows[arm])
            assert metrics["tokens"] == report["all"]["tokens"]
            for metric in ("kl", "agreement", "ppl_bf16", "ppl"):
                np.testing.assert_allclose(
                    metrics[metric], report["all"][metric][0], rtol=1e-7
                )

        def compare(key, selected):
            a, b = selected["ours"], selected["xy"]
            out[key] = {
                "ours": summary(a),
                "xy": summary(b),
                "ours_minus_xy": paired(a, b),
            }

        compare(name, rows)
        if task == "dev" and name.endswith(("assistant", "observation")):
            compare(
                name + "-swe",
                {k: [r for r in v if r["kind"] == "swe"] for k, v in rows.items()},
            )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("tasks", nargs="+", choices=("dev", "reverse"))
    args = p.parse_args()
    d = {k: v for t in args.tasks for k, v in report(args.root, t).items()}
    print(json.dumps(d, indent=2, allow_nan=False))
