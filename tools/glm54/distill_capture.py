"""Cache calibration-only native and perturbed paths for fitting visit-aware corrections."""

import json
from pathlib import Path

import torch
from model import feed, routes
from pack import digest
from stream import load, run, save
from visit_replay import OUT, apply, variants
from xy_pilot import inputs

ROOT = Path("audit/distill")
BANK = ROOT / "cal"


@torch.inference_mode()
def main():
    rows, _, _ = inputs()
    meta = json.loads((OUT / "fit.json").read_text())
    assert digest(Path("audit/native-v2.pt")) == meta["calibration"]
    ROOT.mkdir(exist_ok=True)
    ids = torch.cat([t for _, t in rows])
    assert len(ids) == 135401
    save(ROOT / "inputs.st", ids=ids, lengths=torch.tensor([len(t) for _, t in rows]))
    count = len(ids)

    def capture(step, i, block, h, x):
        if step in (53, 81):
            save(ROOT / f"before{step}.st", h=h)
        if step == 53:
            first = load(Path("audit/xy-loop/first53.st"))["x"][:count]
            assert torch.equal(*x.chunk(2))
            assert torch.equal(x[:count], first)
            states = variants(block, meta)
        pieces = []
        for j, (z, a) in enumerate(zip(h.chunk(2), x.chunk(2), strict=True)):
            if step == 53:
                apply(block.mlp, states["B" if j == 0 else "S"])
            _, w, ix = block.mlp.gate(a)
            pieces.append(feed(block, z, a, routes(ix, w)))
            if step < 53:
                assert torch.equal(h[:count], h[count:])
                pieces.append(pieces[0])
                break
        result = torch.cat(pieces)
        if step in (25, 53, 81):
            save(ROOT / f"after{step}.st", y=result)
        return result

    final = run(rows + rows, BANK, probe=capture, limit=82)
    save(ROOT / "exit.st", h=final)
    print("calibration trajectories ready", flush=True)


if __name__ == "__main__":
    main()
