"""Recover original prefixes for matched development targets without altering splits."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import panels
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    archive = torch.load("panels.pt", weights_only=True)
    keep = json.loads((args.folder / "common-v2.json").read_text())["dev"]["indices"]
    prefixes = []
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "regenerated.pt"
        panels.main(path, development_prefixes=prefixes)
        again = torch.load(path, weights_only=True)
    for split in ("dev", "test"):
        for (k, x), (m, y) in zip(archive[split], again[split], strict=True):
            if k != m or not torch.equal(x, y):
                raise ValueError(f"panel changed in {split}")
    for i in keep:
        kind, window = archive["dev"][i]
        if kind not in ("swe", "search", "tool"):
            continue
        ids = prefixes[i]
        if not torch.equal(ids[-len(window) :], window) or not torch.equal(
            ids[: len(window)], archive["anchored"][i][1]
        ):
            raise ValueError(f"prefix mismatch at row {i}")
        path = args.folder / f"context{i}.pt"
        if path.exists():
            if not torch.equal(ids, torch.load(path, weights_only=True)):
                raise ValueError(f"previously recovered prefix differs at row {i}")
        else:
            with path.open("xb") as f:
                torch.save(ids, f)
        print("verified", i, len(ids), flush=True)


if __name__ == "__main__":
    main()
