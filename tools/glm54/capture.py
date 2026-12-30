from pathlib import Path

import torch
from stream import run, save
from verify import training

WORK = Path("sensitivity")


def rows():
    cal = training()
    generator = torch.Generator().manual_seed(54)
    short = [cal[i] for i in torch.randperm(1440, generator=generator)[:64]]
    long = [cal[1440 + i] for i in torch.randperm(360, generator=generator)[:16]]
    dev = torch.load("panels.pt", weights_only=True)["dev"]
    keep = torch.load("keep.pt", weights_only=True)["dev"]
    selected = {}
    for i in keep:
        kind, t = dev[i]
        selected.setdefault((kind, len(t)), dev[i])
    return short + long, list(selected.values())


def snapshot(step, i, h, x):
    if step in (3, 26, 53, 54, 81, 105):
        save(WORK / f"step{step}.st", x=x, h=h)


if __name__ == "__main__":
    cal, dev = rows()
    print(
        "cal",
        sum(len(t) for _, t in cal),
        "dev",
        sum(len(t) for _, t in dev),
        flush=True,
    )
    run(cal + dev, WORK, snapshot=snapshot)
