"""Layer 3 routed error on intact dev targets after a small corrected-calibration fit."""

import argparse
import json
from pathlib import Path

import torch
from fit import ExpertFit, hidden
from model import routes
from pack import decode_pair, digest
from stream import load, run, save

ROOT = Path("audit")


def inputs():
    path = ROOT / "native-v2.pt"
    manifest = json.loads((ROOT / "common-v2.json").read_text())
    assert digest(path) == manifest["calibration_sha256"]
    assert (
        digest(ROOT / "matched.pt")
        == json.loads((ROOT / "context-comparison/inputs.json").read_text())["samples"]
    )
    data = torch.load(path, weights_only=True)
    generator = torch.Generator().manual_seed(54)
    rows = []
    for name, count in [("short", 40), ("long", 8)]:
        indices = torch.randperm(len(data[name]), generator=generator)[:count].tolist()
        rows.extend((name, data[name][i]) for i in indices)
        print(name, indices, flush=True)
    print("calibration", sum(len(t) for _, t in rows), flush=True)
    samples = torch.load(ROOT / "matched.pt", weights_only=True)
    positions = {
        role: torch.cat([s[role].roll(-1) for s in samples]).cuda()
        for role in ("observation", "assistant")
    }
    assert all(not s[role][0] for s in samples for role in positions)
    return rows, samples, positions


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", choices=("base", "outer", "promote"), default="base")
    args = parser.parse_args()
    work = ROOT / ("xy-pilot" if args.panel == "base" else "xy-" + args.panel)
    work.mkdir(exist_ok=True)
    rows, _, positions = inputs()
    experts = torch.randperm(256, generator=torch.Generator().manual_seed(57))[
        :8
    ].tolist()

    def probe(step, i, block, h, x):
        assert step == i == 3
        fitter = ExpertFit(block.mlp, x, i)
        dev = block.post_attention_layernorm(load(ROOT / "trace/teacher3.st")["h"])
        _, w, idx = block.mlp.gate(dev)
        pairs = routes(idx, w)
        records = {}
        trials = {
            "base": [(4, 4), (2.5, 3.5), (3, 3.5)],
            "outer": [(3.5, 4), (4, 3)],
            "promote": [(4, 4), (4, 5), (3.5, 4), (3.5, 5)],
        }
        for a, b in trials[args.panel]:
            ups, g = fitter.up(experts, a)
            downs, d = fitter.down(experts, ups, b)
            key = f"{a}-{b}"
            records[key] = {}
            for j, e in enumerate(experts):
                payload = {
                    f"mlp.experts.{e}.{name}.{k}": v
                    for name, state in [("gate_up", g[j]), ("down", d[j])]
                    for k, v in state.items()
                }
                size = sum(t.nbytes for t in payload.values())
                assert size == 6144 * 2048 * (2 * a + b) / 8 + 36872
                file = work / "example.st"
                save(file, **payload)
                u, v = decode_pair(load(file), e)
                assert torch.equal(u, ups[j]) and torch.equal(v, downs[j])
                ids, wt = pairs[e]
                z = dev[ids]
                y = hidden(z, fitter.ex.gate_up_proj[e].T) @ fitter.ex.down_proj[e].T
                error = (hidden(z, u) @ v).float() - y.float()
                records[key][e] = {}
                calids, calwt = fitter.pairs[e]
                cx = x[calids]
                teacher = (
                    hidden(cx, fitter.ex.gate_up_proj[e].T) @ fitter.ex.down_proj[e].T
                )
                diff = (hidden(cx, u) @ v).float() - teacher.float()
                records[key][e]["calibration_sse"] = float(
                    ((diff * calwt[:, None]) ** 2).sum()
                )
                for role, mask in positions.items():
                    active = mask[ids]
                    records[key][e][role] = [
                        int(active.sum()),
                        float(((error * wt[:, None])[active] ** 2).sum()),
                        float(((y.float() * wt[:, None])[active] ** 2).sum()),
                    ]
            for role in positions:
                n, loss, total = map(
                    sum, zip(*(r[role] for r in records[key].values()), strict=True)
                )
                print(key, role, n, (loss / total) ** 0.5, flush=True)
            (work / "scores.json").write_text(
                json.dumps(records, indent=2, allow_nan=False)
            )
        return h

    run(rows, work, limit=4, probe=probe)


if __name__ == "__main__":
    main()
