"""Measure BF16 vs a fixed pack on the same targets with two prefix lengths."""

import argparse
import json
from pathlib import Path

import torch
from compare import compare
from pack import Pack, digest
from stream import load, run


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("pack", type=Path)
    args = parser.parse_args()
    root = args.folder
    controls = []
    for name in ("control", "long-control"):
        controls.extend(json.loads((root / f"{name}.json").read_text()))
    if {r["dev"] for r in controls} != {51, 50, 47, 56, 49, 43} or any(
        not r["hidden_equal"] or r["disagreements"] or r["kl"] != 0 for r in controls
    ):
        raise ValueError("Investigate BF16 discrepancy before comparing weights")
    samples = torch.load(root / "matched.pt", weights_only=True)
    rows = [(s["kind"], s["ids"]) for s in samples]
    rows.extend([(k, ids[-2048:].clone()) for k, ids in list(rows)])
    output = root / "context-comparison"
    output.mkdir()
    (output / "inputs.json").write_text(
        json.dumps(
            {
                "pack_manifest": digest(args.pack / "SHA256SUMS"),
                "samples": digest(root / "matched.pt"),
                "indices": [s["index"] for s in samples],
            }
        )
    )
    for path, pack in [("bf16", None), ("candidate", Pack(args.pack))]:
        print(path, flush=True)
        run(rows, output / path, packed=pack)
    ids = torch.cat([t for _, t in rows])
    states = [load(output / name / "final.st") for name in ("bf16", "candidate")]
    assert all(torch.equal(state["ids"].cpu(), ids) for state in states)
    lengths = [len(t) for _, t in rows]
    n = len(samples)
    for group, mode in enumerate(("full", "crop")):
        inputs = rows[group * n : (group + 1) * n]
        hidden = [
            torch.cat(state["h"].split(lengths)[group * n : (group + 1) * n])
            for state in states
        ]
        for role in ("observation", "assistant"):
            masks = [
                s[role][-len(t) :] for s, (_, t) in zip(samples, inputs, strict=True)
            ]
            assert all(
                not mask[0]
                and mask.sum() == s[role].sum()
                and torch.equal(t[mask], s["ids"][s[role]])
                for mask, s, (_, t) in zip(masks, samples, inputs, strict=True)
            )
            print(mode, role, flush=True)
            compare(inputs, *hidden, output / f"{mode}-{role}.json", masks)


if __name__ == "__main__":
    main()
