"""End-to-end development check of an exact prefix with a 4-bit EXL3 suffix."""

import argparse
import json
from pathlib import Path

import torch
from batch_layout import clean_panel, validate_batch
from compare import compare
from model import INDEX, PREFIX, read
from pack import Pack, digest
from stream import load, run


class Hybrid:
    def __init__(self, folder, start):
        self.pack = Pack(folder)
        self.start = start

    def __call__(self, i):
        if i >= self.start:
            return self.pack(i)
        prefix = f"{PREFIX}layers.{i}."
        return read(k for k in INDEX if k.startswith(prefix))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("start", type=int, choices=[3, *range(54, 78)])
    args = parser.parse_args()
    root = Path("audit")
    folder = Path("baseline4")
    meta = json.loads((root / "context-comparison/inputs.json").read_text())
    assert digest(folder / "SHA256SUMS") == meta["pack_manifest"]
    assert digest(root / "matched.pt") == meta["samples"]
    samples = torch.load(root / "matched.pt", weights_only=True)
    matched = [(s["kind"], s["ids"]) for s in samples]
    rows, labels = clean_panel("dev")
    work = root / f"streamed{args.start}"
    work.mkdir()
    # No intermediate reference activations, routing indices or logits are
    # used by the candidate. Load references only after its forward pass.
    y = run(matched + rows, work, packed=Hybrid(folder, args.start))
    n = sum(len(t) for _, t in matched)
    # Full batch equivalence matters even when the prefixes are identical.
    gold_dir = root / "broad/source"
    if not (gold_dir / "final.st").exists():
        print(
            "Run broad_suffix.py to create and score the matched reference", flush=True
        )
        return
    ref = load(gold_dir / "final.st")
    validate_batch(ref, matched + rows)
    for role in ("observation", "assistant"):
        path = work / f"matched-{role}.json"
        print(path, flush=True)
        compare(matched, ref["h"][:n], y[:n], path, [s[role] for s in samples])
        sweep = json.loads((root / "suffix.json").read_text())
        if str(args.start) in sweep:
            earlier = sweep[str(args.start)][role]
            for prev, cur in zip(
                earlier, json.loads(path.read_text())["rows"], strict=True
            ):
                assert prev[0] == cur["sums"][0] and prev[2] == cur["sums"][2]
                assert abs(prev[1] - cur["sums"][1]) < 1e-5 * prev[0]
    for role in ("observation", "assistant", "all"):
        path = work / f"common-{role}.json"
        print(path, flush=True)
        if role == "observation":
            select = [x == 7 for x in labels]
        elif role == "assistant":
            select = [x <= 3 for x in labels]
        else:
            select = None
        compare(rows, ref["h"][n:], y[n:], path, select)
    print("verified", args.start, flush=True)


if __name__ == "__main__":
    main()
