"""Re-evaluate every fresh continuation and an equal-length source answer control."""

import argparse
from pathlib import Path

import torch
from live_decode import EOS, ROOT
from pack import Pack
from stream import run
from xy_reader import Xylolabs


def panel():
    names, prompts, answers, states = torch.load(
        ROOT / "generation.pt", weights_only=True
    )
    old = torch.load("audit/xytest/text.pt", weights_only=True)
    rows = []
    bounds = []
    for k, p, a in zip(names, prompts, answers, strict=True):
        assert a[-1] in EOS or len(a) == 256
        count = len(a) - int(a[-1] in EOS)
        assert p[-3:] == [154828, 154841, 154842]
        ids = torch.tensor(p + a)
        rows.append((k, ids))
        bounds.append((len(p), count))
    for i in range(12, 28):
        j = int(names[i].replace("chat", "").replace("sample", ""))
        t = old[j][1]
        b, n = bounds[i]
        assert torch.equal(t[:b], rows[i][1][:b]) and len(t) >= b + n
        rows.append(("original-" + names[i], t[: b + n]))
        bounds.append((b, n))
    return rows, bounds, states


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=["teacher", "ours", "xy"])
    arm = p.parse_args().arm
    torch.backends.cuda.matmul.allow_tf32 = False
    rows, _, _ = panel()
    opts = {}
    if arm == "ours":
        opts["packed"] = Pack(Path("baseline4"))
    if arm == "xy":
        reader = Xylolabs()
        opts.update(packed=reader, read_top=reader.top)
    run(rows, ROOT / arm, resident=True, **opts)
    print("ready", arm, flush=True)
