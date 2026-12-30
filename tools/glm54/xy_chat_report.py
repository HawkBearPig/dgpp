"""Resample paired conversations with fixed answer tokens and changed history."""

import argparse
import json
from pathlib import Path

import numpy as np


def contrast(empty, restored):
    a, b = [np.array(d["rows"], dtype=np.float64) for d in (empty, restored)]
    np.testing.assert_array_equal(a[:, 0], b[:, 0])
    assert a.shape == b.shape == (40, 8) and (a[:, 0] > 0).all()
    draws = np.random.default_rng(54).integers(40, size=(10000, 40))
    result = {}
    counts = a[:, 0]
    for name, i in [("ours", 2), ("xy", 5)]:
        delta = b[:, i] - a[:, i]
        resampled = delta[draws].sum(1) / counts[draws].sum(1)
        result[name] = {
            "lower_with_reasoning": int((delta < 0).sum()),
            "kl_delta": float(delta.sum() / counts.sum()),
            "interval": np.quantile(resampled, [0.025, 0.975]).tolist(),
            "medians": [float(np.median(x[:, i] / counts)) for x in (a, b)],
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    root = p.parse_args().root
    empty, restored = [
        json.loads((root / f"chat-{k}.json").read_text()) for k in ("empty", "restored")
    ]
    out = {}
    for k in (
        "user",
        "system",
        "answer",
        "first16",
        "first32",
        "first64",
        "after64",
        "65-128",
        "129-end",
    ):
        out[k] = contrast(empty[k], restored[k])
    print(json.dumps(out, indent=2, allow_nan=False))
