"""Compare replay scores using a paired bootstrap over complete input windows."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


def interval(base, arm, draws=10000):
    a, b = [np.asarray(r["rows"], dtype=float) for r in (base, arm)]
    if a.shape != b.shape or not np.array_equal(a[:, [0, 1, 4]], b[:, [0, 1, 4]]):
        raise ValueError("Unmatched windows, counts or teacher losses")
    ix = np.random.default_rng(54).integers(len(a), size=(draws, len(a)))
    diff = (b[:, 2] - a[:, 2])[ix].sum(1) / a[:, 1][ix].sum(1)
    return np.quantile(diff, [0.025, 0.975])


TARGETS = {"reasoning", "answer", "assistant", "calls", "swe", "intact-answer"}
AUDIT = TARGETS - {"reasoning", "answer"}


def thinking_only(report, counts):
    rows = []
    if {str(row[0]): row[1] for row in report["rows"]} != {
        k: sum(c.values()) for k, c in counts.items()
    }:
        raise ValueError("Coverage does not match scored windows")
    for row in report["rows"]:
        if counts[str(row[0])] == {"thinking": row[1]}:
            rows.append(row)
    if not rows:
        return None
    _, n, kl, agree, b, c = np.sum(rows, axis=0)
    return {
        "tokens": int(n),
        "kl": kl / n,
        "top1": agree / n,
        "teacher_ppl": math.exp(b / n),
        "ppl": math.exp(c / n),
        "rows": rows,
    }


def main(root, diagnostics=False):
    data = {f.stem: json.loads(f.read_text()) for f in sorted(root.glob("*.json"))}
    path = root.parent / "coverage.json"
    audit = json.loads(path.read_text())["targets"] if path.exists() else {}
    for key, base in data["base"].items():
        if key == "budget":
            continue
        if diagnostics:
            print("Unfiltered diagnostic only")
        elif key not in TARGETS:
            continue
        elif key in AUDIT:
            if key not in audit:
                print(f"{key} unavailable without thinking_coverage.py output")
                continue
            for row in data.values():
                row[key] = thinking_only(row[key], audit[key])
            base = data["base"][key]
            if base is None:
                print(f"{key} unavailable without confirmed thinking targets")
                continue
        print(
            f"{key} n={base['tokens']}, {len(base['rows'])} windows, BF16 PPL {base['teacher_ppl']:.5f}"
        )
        print("plan           KL     top1%    PPL       95% delta KL vs base")
        for name, row in sorted(data.items(), key=lambda x: x[1][key]["kl"]):
            r = row[key]
            lo, hi = interval(base, r)
            print(
                f"{name:10} {r['kl']:.6f} {100 * r['top1']:7.3f} {r['ppl']:9.5f} [{lo:+.6f},{hi:+.6f}]"
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument(
        "--diagnostics",
        action="store_true",
        help="Show unfiltered diagnostic panels instead of selection metrics",
    )
    args = p.parse_args()
    main(args.root, args.diagnostics)
