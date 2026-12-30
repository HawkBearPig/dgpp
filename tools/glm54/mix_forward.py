"""Validation forward for the frozen held-out panels."""

import argparse
from pathlib import Path

import torch
from load_mixed7 import config, load_layer
from mix_eval import check, top
from mix_pack import OUT
from model import layer, read
from pack import Pack
from stream import save, stages

ROOT = Path("mix7/eval")
DEPTH = [7, 15, 25, 39, 53, 67, 81, 93, 105]


@torch.inference_mode()
def forward(name):
    check()
    folder = ROOT / name
    d = torch.load(ROOT / "hold.pt", weights_only=True)
    rows = d["rows"]
    reader = Pack(Path("baseline4")) if name == "original" else None
    if name == "v2":
        cfg, widths = config(OUT)
    pos = torch.cat(d["eligible"]).roll(-1).nonzero().flatten()
    indices = (
        pos[
            torch.randperm(len(pos), generator=torch.Generator().manual_seed(54))[:8192]
        ]
        .sort()
        .values.cuda()
    )
    print("start", name, len(rows), d["sizes"], flush=True)

    def capture(step, h):
        if step in DEPTH:
            save(folder / f"depth{step}.st", pos=indices, h=h[indices])

    steps = stages(
        rows,
        folder,
        after_block=capture,
        packed=reader,
        read_top=top if name == "v2" else read,
        resident=True,
        panel_sizes=d["sizes"],
    )
    request = next(steps)
    for step in range(106):
        i, _ = request
        block = load_layer(OUT, i, cfg, widths) if name == "v2" else layer(*request)
        try:
            request = steps.send(block)
        except StopIteration as end:
            assert step == 105
            assert torch.isfinite(end.value).all()
        del block

    print("complete", name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=["v2", "original", "bf16"])
    forward(p.parse_args().name)
