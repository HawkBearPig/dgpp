"""Compare shared expert splits on both visits with joint calibration and separate scores."""

import json
from pathlib import Path

import torch
from fit import ExpertFit, hidden
from model import routes
from pack import decode_pair
from stream import load, run, save
from xy_pilot import inputs

WORK = Path("audit/xy-loop")


def measure(z, w, mlp, e, up, down):
    target = hidden(z, mlp.experts.gate_up_proj[e].T) @ mlp.experts.down_proj[e].T
    diff = (hidden(z, up) @ down).float() - target.float()
    return (diff * w[:, None]).square().sum(-1), (
        target.float() * w[:, None]
    ).square().sum(-1)


@torch.inference_mode()
def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    train, samples, positions = inputs()
    cut = sum(len(t) for _, t in train)
    rows = train + [(s["kind"], s["ids"]) for s in samples]
    WORK.mkdir(exist_ok=True)

    def capture(step, i, h, x):
        if i not in (26, 53):
            return
        if step == i:
            save(WORK / f"first{i}.st", x=x)
            return
        save(WORK / f"second{i}.st", x=x)

    run(rows, WORK, limit=82, snapshot=capture, loop_math="fp32-row")
    for i in (26, 53):
        score(i, cut, positions)


def score(i, cut, positions):
    from model import layer

    mlp = layer(i).mlp
    xs = [load(WORK / f"{visit}{i}.st")["x"] for visit in ("first", "second")]
    train = torch.cat([x[:cut] for x in xs])
    fitter = ExpertFit(mlp, train, i)
    dev = []
    for x in xs:
        z = x[cut:]
        _, w, ids = mlp.gate(z)
        dev.append((z, routes(ids, w)))
    experts = torch.randperm(256, generator=torch.Generator().manual_seed(54 + i))[
        :8
    ].tolist()
    records = {}
    for a, b in [(4, 4), (4, 5), (3.5, 5), (3, 3.5)]:
        key = f"{a}-{b}"
        ups, g = fitter.up(experts, a)
        downs, d = fitter.down(experts, ups, b)
        records[key] = {}
        for j, e in enumerate(experts):
            payload = {
                f"mlp.experts.{e}.{name}.{k}": v
                for name, state in [("gate_up", g[j]), ("down", d[j])]
                for k, v in state.items()
            }
            save(WORK / "example.st", **payload)
            u, v = decode_pair(load(WORK / "example.st"), e)
            assert torch.equal(u, ups[j]) and torch.equal(v, downs[j])
            ids, w = fitter.pairs[e]
            loss, _ = measure(train[ids], w, mlp, e, u, v)
            stats = {"calibration_sse": float(loss.sum())}
            for visit, (z, pairs) in enumerate(dev, 1):
                ix, w = pairs[e]
                loss, energy = measure(z[ix], w, mlp, e, u, v)
                for role, mask in positions.items():
                    active = mask[ix]
                    stats[f"{visit}-{role}"] = [
                        int(active.sum()),
                        float(loss[active].sum()),
                        float(energy[active].sum()),
                    ]
            records[key][e] = stats
        print("scored", i, key, flush=True)
        (WORK / f"layer{i}.json").write_text(
            json.dumps(records, indent=2, allow_nan=False)
        )


if __name__ == "__main__":
    main()
