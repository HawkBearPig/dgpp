"""Select development and test rows disjoint from the retokenized Ergo calibration."""

import hashlib

import torch
from panels import shingles


def training():
    data = torch.load("cal.pt", weights_only=True)
    rows = []
    for name, sha in [
        ("short", "bc70b92f82c6d8a5a1fdde635c83ba2a2862326480a5704c2cbbd3733d05e6d5"),
        ("long", "c2d4408539d9073d5683510c58673abc4de714cb93fbca6c97b7e8b3044dc438"),
    ]:
        assert hashlib.sha256(data[name].numpy().tobytes()).hexdigest() == sha
        rows.extend((name, t) for t in data[name])
    return rows


if __name__ == "__main__":
    forbidden = set()
    for _, ids in training():
        forbidden.update(shingles(ids))
    panels = torch.load("panels.pt", weights_only=True)
    keep = {}
    for name in ("dev", "test"):
        keep[name] = [
            i
            for i, (_, ids) in enumerate(panels[name])
            if forbidden.isdisjoint(shingles(ids))
        ]
        print(
            name,
            len(keep[name]),
            [i for i in range(len(panels[name])) if i not in keep[name]],
            flush=True,
        )
    torch.save(keep, "keep.pt")
