"""Check calibration overlap with existing panel membership without scoring."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from panels import shingles


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    data = torch.load(args.candidate, weights_only=True)
    forbidden = set()
    for key in ["short", "long"]:
        for ids in data[key]:
            forbidden.update(shingles(ids))
    panels = torch.load("panels.pt", weights_only=True)
    keep = torch.load("keep.pt", weights_only=True)
    report = {
        "calibration_sha256": hashlib.sha256(args.candidate.read_bytes()).hexdigest()
    }
    for name in ("dev", "test"):
        lost = [
            i
            for i in keep[name]
            if not forbidden.isdisjoint(shingles(panels[name][i][1]))
        ]
        print(
            name,
            "original",
            len(keep[name]),
            "new exclusions",
            lost,
            "survivors",
            len(keep[name]) - len(lost),
        )
        clean = [i for i in keep[name] if i not in lost]
        report[name] = {
            "indices": clean,
            "excluded": lost,
            "sha256": [
                hashlib.sha256(
                    panels[name][i][1].numpy().astype("<i4").tobytes()
                ).hexdigest()
                for i in clean
            ],
        }
        if lost:
            print("Rebuild a common clean panel before comparing candidates.")

    if args.out:
        with args.out.open("x") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
