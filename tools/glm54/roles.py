"""Role-aware GLM cache diagnostics, preserving the entire teacher-forced prefix."""

from pathlib import Path

import torch
from compare import compare
from panels import shingles
from segments import masks
from stream import load
from unique import unique
from verify import training


def main():
    data = torch.load("panels.pt", weights_only=True)
    keep = torch.load("keep.pt", weights_only=True)["dev"]
    rows = [data["anchored"][i] for i in keep]
    seen = set()
    for _, t in training() + data["test"]:
        seen.update(shingles(t))
    labels = [masks(t) * unique(t, seen) for _, t in rows]
    path = Path("anchored")
    state = load(path / "final.st")
    assert torch.equal(state["ids"].cpu(), torch.cat([t for _, t in rows] * 2))
    for name, selected in [
        ("assistant", [t > 0 for t in labels]),
        ("late", [(t > 0) & (torch.arange(len(t)) >= 2048) for t in labels]),
        ("reasoning", [t == 2 for t in labels]),
        ("response", [t == 1 for t in labels]),
        ("calls", [t == 3 for t in labels]),
    ]:
        if sum(int(t.sum()) for t in selected):
            print(name, sum(int(t.any()) for t in selected), flush=True)
            compare(rows, *state["h"].chunk(2), path / (name + ".json"), selected)


if __name__ == "__main__":
    main()
