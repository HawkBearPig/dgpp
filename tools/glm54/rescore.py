"""Recover assistant boundaries before cropping. Reuse already computed activations."""

from pathlib import Path

import torch
from compare import compare
from panels import main
from pilot import main as pilot
from stream import load

if __name__ == "__main__":
    main("labeled.pt")
    data = torch.load("labeled.pt", weights_only=True)
    keep = torch.load("keep.pt", weights_only=True)["dev"]
    work = Path("cache-dev")
    state = load(work / "final.st")
    full = data["dev"]
    assert torch.equal(state["ids"].cpu(), torch.cat([t for _, t in full] * 2))

    def subset(h):
        rows = h.split([len(t) for _, t in full])
        return torch.cat([rows[i] for i in keep])

    compare(
        [full[i] for i in keep],
        *[subset(h) for h in state["h"].chunk(2)],
        work / "assistant.json",
        [data["labels"]["dev"][i] > 0 for i in keep],
    )
    del state
    pilot(77, 256, assistant=True)
