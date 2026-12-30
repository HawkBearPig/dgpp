"""Leave shared prompts in context, excluding positions in matching 48-token runs."""

from pathlib import Path

import numpy as np
import torch
from compare import compare
from panels import shingles
from stream import load
from verify import training


def unique(ids, seen):
    data = np.asarray(ids, dtype="<i4").tobytes()
    diff = np.zeros(len(ids) + 1, dtype=np.int32)
    for i in range(len(ids) - 47):
        if hash(data[4 * i : 4 * (i + 48)]) in seen:
            diff[i] += 1
            diff[i + 48] -= 1
    seen.update(shingles(ids))
    return torch.from_numpy(diff.cumsum()[:-1] == 0)


def main():
    panels = torch.load("panels.pt", weights_only=True)
    keep = torch.load("keep.pt", weights_only=True)["dev"]
    rows = [panels["anchored"][i] for i in keep]
    seen = set()
    for _, t in training() + panels["test"]:
        seen.update(shingles(t))
    masks = [unique(t, seen) for _, t in rows]
    work = Path("anchored")
    data = load(work / "final.st")
    assert torch.equal(data["ids"].cpu(), torch.cat([t for _, t in rows] * 2))
    compare(rows, *data["h"].chunk(2), work / "unique.json", masks)


if __name__ == "__main__":
    main()
