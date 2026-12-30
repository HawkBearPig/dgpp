"""Recreate and verify the sampled layer 53 matrices before downstream replay."""

import json
import math
from pathlib import Path

import torch
from fit import ExpertFit
from loop_pilot import WORK, measure
from model import layer
from pack import decode_pair, digest
from stream import load, save
from xy_pilot import inputs

OUT = Path("audit/visit53")


@torch.inference_mode()
def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    rows, _, _ = inputs()
    cut = sum(len(t) for _, t in rows)
    assert cut == 135401
    OUT.mkdir(exist_ok=True)
    original = json.loads((WORK / "layer53.json").read_text())
    experts = torch.randperm(256, generator=torch.Generator().manual_seed(107))[
        :8
    ].tolist()
    assert list(map(int, original["4-4"])) == experts
    mlp = layer(53).mlp
    x = torch.cat(
        [load(WORK / f"{visit}53.st")["x"][:cut] for visit in ("first", "second")]
    )
    fitter = ExpertFit(mlp, x, 53)
    losses = {}
    hashes = {}
    for a, b in [(4, 4), (4, 5), (3, 3.5), (3.5, 5)]:
        key = f"{a}-{b}"
        ups, g = fitter.up(experts, a)
        downs, d = fitter.down(experts, ups, b)
        params = {
            f"mlp.experts.{e}.{name}.{k}": v
            for j, e in enumerate(experts)
            for name, state in [("gate_up", g[j]), ("down", d[j])]
            for k, v in state.items()
        }
        file = OUT / f"{key}.st"
        save(file, **params)
        hashes[key] = digest(file)
        payload = load(file)
        losses[key] = {}
        for j, e in enumerate(experts):
            up, down = decode_pair(payload, e)
            assert torch.equal(up, ups[j]) and torch.equal(down, downs[j])
            ix, w = fitter.pairs[e]
            loss, _ = measure(x[ix], w, mlp, e, up, down)
            value = float(loss.sum())
            assert math.isclose(
                value, original[key][str(e)]["calibration_sse"], rel_tol=1e-5
            ), (key, e, value)
            losses[key][e] = value
        print("reproduced", key, flush=True)
    choices = {}
    for low in ["4-4", "3.5-5"]:
        order = sorted(experts, key=lambda e: losses["4-5"][e] - losses[low][e])
        choices[low] = order[:4]
    report = {
        "experts": experts,
        "upgrade": choices,
        "files": hashes,
        "samples": digest(Path("audit/matched.pt")),
        "calibration": digest(Path("audit/native-v2.pt")),
    }
    (OUT / "fit.json").write_text(json.dumps(report, indent=2))
    print("ready", choices, flush=True)


if __name__ == "__main__":
    main()
