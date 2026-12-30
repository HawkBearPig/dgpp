"""Prepare exact per-route contributions from the calibration capture."""

import json

import torch
from distill_capture import ROOT
from fit import hidden
from loop_math import blend, gate
from model import layer, read
from pack import digest
from stream import load, save
from visit_replay import OUT, apply, mlp, variants

VISITS = ("entry", "clean", "shifted")


def prepare_context():
    top = read(
        [f"loop_region_gate_1_{c}.{p}" for c in (0, 1) for p in ("weight", "bias")]
    )

    def beta(x, i):
        return gate(
            x,
            top[f"loop_region_gate_1_{i}.weight"],
            top[f"loop_region_gate_1_{i}.bias"],
            "native",
        )

    origin = load(ROOT / "after25.st")["y"]
    assert torch.equal(*origin.chunk(2))
    first = load(ROOT / "after53.st")["y"]
    b0 = beta(origin, 0)
    start = blend(origin, first, b0, "native")
    b1 = beta(start, 1)
    target = blend(start, load(ROOT / "after81.st")["y"], b1, "native")
    assert torch.equal(target, load(ROOT / "exit.st")["h"])
    return {
        "entry": (origin.chunk(2)[0], b0.chunk(2)[0], start.chunk(2)[0]),
        "clean": (start.chunk(2)[0], b1.chunk(2)[0], target.chunk(2)[0]),
        "shifted": (start.chunk(2)[1], b1.chunk(2)[1], target.chunk(2)[1]),
    }


@torch.inference_mode()
def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    meta = json.loads((OUT / "fit.json").read_text())
    assert digest(ROOT.parent / "native-v2.pt") == meta["calibration"]
    ctx = prepare_context()
    block = layer(53)
    sets = variants(block, meta)
    experts = meta["experts"]
    for name in VISITS:
        step = 53 if name == "entry" else 81
        k = int(name == "shifted")
        h = load(ROOT / f"before{step}.st")["h"].chunk(2)[k].clone()
        apply(block.mlp, sets["B"])
        expected = load(ROOT / f"after{step}.st")["y"].chunk(2)[k]
        assert torch.equal(mlp(block, h)[0], expected)
        apply(block.mlp, sets["S"])
        q, _ = mlp(block, h)
        if name == "entry":
            assert torch.equal(q, load(ROOT / "after53.st")["y"].chunk(2)[1])
        x = block.post_attention_layernorm(h)
        _, w, idx = block.mlp.gate(x)
        ix, order = idx.sort(1)
        wt = w.gather(1, order)
        shared = block.mlp.shared_experts(x)
        # Preserve expert accumulation order at every position.
        parts = torch.empty((len(x), 8, 6144), device=x.device, dtype=x.dtype)
        ex = block.mlp.experts
        extra = {}
        # Never train on development rows.
        assert len(x) == 135401
        for e in range(256):
            row, col = (ix == e).nonzero(as_tuple=True)
            z = hidden(x[row], ex.gate_up_proj[e].T)
            y = z @ ex.down_proj[e].T
            parts[row, col] = (y * wt[row, col, None]).to(x.dtype)
            if e in experts:
                extra[f"{e}.row"] = row.contiguous()
                extra[f"{e}.col"] = col.contiguous()
                extra[f"{e}.z"] = z
                extra[f"{e}.y"] = y
                extra[f"{e}.w"] = wt[row, col, None]
        acc = torch.zeros_like(h)
        for i in range(8):
            acc.add_(parts[:, i])
        assert torch.equal(h + (acc + shared), q)
        start, beta, target = ctx[name]
        save(
            ROOT / (name + ".st"),
            h=h,
            parts=parts,
            shared=shared,
            start=start.clone(),
            beta=beta.clone(),
            target=target.clone(),
            **extra,
        )
        print("prepared", name, flush=True)
        del parts, extra, x, shared, q, expected, acc
    print("ready", flush=True)


if __name__ == "__main__":
    main()
