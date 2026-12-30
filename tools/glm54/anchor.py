"""Cache-only comparison from original GLM conversation starts on matched dev sessions."""

from pathlib import Path

import torch
from compare import compare
from panels import main
from stream import load, run


def experiment():
    work = Path("anchored")
    data = torch.load("panels.pt", weights_only=True)
    if "anchored" not in data:
        old = data
        main()
        data = torch.load("panels.pt", weights_only=True)
        for key in ("dev", "test"):
            for (k, x), (m, y) in zip(old[key], data[key], strict=True):
                assert k == m and torch.equal(x, y)
    keep = torch.load("keep.pt", weights_only=True)["dev"]
    rows = [data["anchored"][i] for i in keep]
    assert all(t[:2].tolist() == [154822, 154824] for _, t in rows)
    print("sessions", len(rows), flush=True)
    if not (work / "final.st").exists():
        run(rows + rows, work, fp8_from=len(rows))
    data = load(work / "final.st")
    assert torch.equal(data["ids"].cpu(), torch.cat([t for _, t in rows] * 2))
    compare(rows, *data["h"].chunk(2), work / "cache.json")


if __name__ == "__main__":
    experiment()
