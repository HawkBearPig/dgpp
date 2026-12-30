"""Construct aligned development probes of tool results and subsequent turns."""

import argparse
import json
from pathlib import Path

import torch
from panels import shingles
from segments import masks
from unique import unique


def transitions(tokens):
    # Return the end of each complete assistant turn after a tool result.
    markers = [
        i
        for i, t in enumerate(tokens.tolist())
        if t in (154820, 154826, 154827, 154828, 154829)
    ]
    for a, b, c in zip(markers, markers[1:], markers[2:]):
        if tokens[a] == 154829 and tokens[b] == 154828 and 154846 in tokens[a:b]:
            yield a, b, c


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    root = args.folder
    archive = torch.load("panels.pt", weights_only=True)
    manifest = json.loads((root / "common-v2.json").read_text())
    excluded = set()
    for p in ["cal.pt", root / "native-v2.pt"]:
        data = torch.load(p, weights_only=True)
        for name in ["short", "long"]:
            for ids in data[name]:
                excluded.update(shingles(ids))
    for _, t in archive["test"]:
        excluded.update(shingles(t))
    samples = []
    for i in manifest["dev"]["indices"]:
        kind, orig = archive["dev"][i]
        if kind not in ("search", "tool", "swe"):
            continue
        ids = torch.load(root / f"context{i}.pt", weights_only=True)
        assert torch.equal(ids[-len(orig) :], orig) and torch.equal(
            ids[: len(orig)], archive["anchored"][i][1]
        )
        assert ids[:2].tolist() == [154822, 154824]
        ids = ids[:8192]
        # Require both token classes within a shared 2,048-token suffix.
        options = [
            (a, b, c)
            for a, b, c in transitions(ids)
            if c > 2048 and c - b < 1984 and c - b > 1
        ]
        if not options:
            print("ineligible", i, kind, flush=True)
            continue
        a, b, c = options[-1]
        full = ids[:c].clone()
        start = c - 2048
        labels = masks(full)
        position = torch.arange(c)
        keep = unique(full, excluded) & (position > start)
        response = keep & (position > b) & (labels > 0)
        observation = keep & (position > a) & (position < b)
        if not response.any() or not observation.any():
            print("no unique pair", i, kind, flush=True)
            continue
        print(i, kind, c, int(observation.sum()), int(response.sum()), flush=True)
        samples.append(
            {
                "index": i,
                "kind": kind,
                "ids": full,
                "assistant": response,
                "observation": observation,
            }
        )
    if not samples:
        raise ValueError("no eligible samples")
    with (root / "matched.pt").open("xb") as f:
        torch.save(samples, f)


if __name__ == "__main__":
    main()
