"""Audit GLM control sequences and cropped roles before scheduling a fit."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch


def audit(rows):
    totals = Counter()
    for ids in rows:
        totals["rows"] += 1
        totals["tokens"] += len(ids)
        for key, start, following in [
            ("observation", 154829, 154845),
            ("assistant", 154828, 154841),
        ]:
            selected = ids[:-1] == start
            totals[key] += int(selected.sum())
            totals[key + "_wrong_prefix"] += int(
                (selected & (ids[1:] != following)).sum()
            )
        for key, token in [
            ("tool_response_open", 154845),
            ("tool_response_close", 154846),
        ]:
            totals[key] += int((ids == token).sum())
    return dict(totals)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("calibration", type=Path)
    parser.add_argument("--dev", type=Path)
    parser.add_argument("--keep", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = torch.load(args.calibration, map_location="cpu", weights_only=True)
    short = list(data["short"])
    if "random_short" in data:
        if data["random_short"] != list(range(664, 720)) or not torch.equal(
            torch.stack(short[664:720]),
            torch.randint(
                154856, (56, 2048), generator=torch.Generator().manual_seed(0)
            ),
        ):
            raise ValueError("unverified random rows")
        short = short[:664] + short[720:]
    result = {"calibration": audit(short + list(data["long"]))}
    if args.dev:
        if not args.keep:
            parser.error("Pass --keep with --dev")
        panel = torch.load(args.dev, map_location="cpu", weights_only=True)
        keep = torch.load(args.keep, map_location="cpu", weights_only=True)["dev"]
        result["dev"] = audit(panel["dev"][i][1] for i in keep)
    print(json.dumps(result, indent=2))
    for name, stats in result.items():
        if stats["observation_wrong_prefix"] or stats["assistant_wrong_prefix"]:
            raise SystemExit(
                f"{name} has unexpected GLM control sequences. Inspect before fitting."
            )


if __name__ == "__main__":
    main()
