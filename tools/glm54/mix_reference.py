"""Prepare bounded BF16 second-visit inputs for the mixed-seven fit."""

import json
from pathlib import Path

import torch
from pack import digest
from stream import run

ROOT = Path("mix7")


def calibration():
    path = ROOT / "cal.pt"
    sha = digest(path)
    assert sha == json.loads((ROOT / "inventory.json").read_text())["digest"]
    data = torch.load(path, weights_only=True)
    rows = [(src, t) for src, _, _, t in data["rows"]]
    subset = [rows[i] for i in data["subset"]]
    assert 780000 < sum(len(t) for _, t in subset) <= 820000
    return rows, subset, sha, ROOT / ("reference-" + sha)


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    rows, subset, sha, path = calibration()
    print("reference", sha, len(subset), flush=True)
    run(subset, path, limit=82, capture=True, resident=True, loop_math="native")
    assert all((path / f"second{i}.st").is_file() for i in range(26, 54))
    (path / "complete").write_text(sha)
