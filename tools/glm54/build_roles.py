"""Recover observation labels before cropping and verify identical panel membership."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from panels import main

if __name__ == "__main__":
    root = Path("audit")
    root.mkdir(exist_ok=True)
    original = torch.load("panels.pt", weights_only=True)
    with TemporaryDirectory(dir=root) as temp:
        path = Path(temp) / "roles.pt"
        main(path, rich=True)
        rich = torch.load(path, weights_only=True)
        for split in ("dev", "test"):
            for (kind, ids), (other, tokens), old, new in zip(
                original[split],
                rich[split],
                original["labels"][split],
                rich["labels"][split],
                strict=True,
            ):
                assert kind == other and torch.equal(ids, tokens)
                assert torch.equal(old, new.masked_fill(new > 3, 0))
                assert new.min() > 0
        path.replace(root / "roles.pt")
