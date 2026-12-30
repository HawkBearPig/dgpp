"""Bootstrap paired changes in full-vocabulary KL across development rows."""

import json
from pathlib import Path

import numpy as np


def paired(left, right):
    assert [(r["kind"], r["length"]) for r in left] == [
        (r["kind"], r["length"]) for r in right
    ]
    a, b = [np.array([r["sums"] for r in rows]) for rows in (left, right)]
    assert np.array_equal(a[:, 0], b[:, 0]) and np.array_equal(a[:, 3], b[:, 3])
    draws = np.random.default_rng(54).integers(len(a), size=(5000, len(a)))
    relative = 100 * (a[draws, 1].sum(1) / b[draws, 1].sum(1) - 1)
    return {
        "relative_kl_percent": 100 * (a[:, 1].sum() / b[:, 1].sum() - 1),
        "interval": np.quantile(relative, [0.025, 0.975]).tolist(),
        "extra_matches": int(a[:, 2].sum() - b[:, 2].sum()),
    }


if __name__ == "__main__":

    def scores(label):
        return json.loads(Path(f"sensitivity/last-{label}.json").read_text())["rows"]

    for name, control in (
        ("mixed-1024", "4-0"),
        ("mixed-908", "3-140"),
        ("mixed-1120", "4-96"),
        ("4-0", "3-140"),
        ("4-96", "4-0"),
    ):
        print(name, control, paired(scores(name), scores(control)))
