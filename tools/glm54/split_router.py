"""Separate expert membership from gate magnitudes and test activation sensitivity."""

import json
from pathlib import Path

import torch
from compare import compare
from model import feed, routes
from pack import Pack, digest
from stream import load, run
from trace_error import OUT, PACK, ROOT, drift


def selected_weights(logits, ids, scale):
    w = logits.float().sigmoid().gather(1, ids)
    return w / (w.sum(dim=1, keepdim=True) + 1e-20) * scale


def probe(step, i, block, h, x):
    teacher = load(OUT / f"teacher{step}.st")
    gate = block.mlp.gate
    chunks = []
    teacher_ids = teacher["ids"]
    for variant, (residual, inputs) in enumerate(
        zip(h.chunk(3), x.chunk(3), strict=True)
    ):
        logits, w, ids = gate(inputs)
        if variant == 0:
            assert torch.equal(
                w, selected_weights(logits, ids, gate.routed_scaling_factor)
            )
        if variant == 1:
            ids = teacher_ids
            w = selected_weights(logits, ids, gate.routed_scaling_factor)
        y = feed(block, residual, inputs, routes(ids, w))
        if variant == 2 and i == 3:
            assert torch.equal(chunks[0], y)
            rng = torch.Generator(device=y.device).manual_seed(54)
            j = torch.randint(y.size(1), (len(y),), device=y.device, generator=rng)
            k = torch.arange(len(y), device=y.device)
            direction = (
                torch.randint(2, (len(y),), device=y.device, generator=rng) * 2 - 1
            ).bfloat16() * torch.inf
            y[k, j] = torch.nextafter(y[k, j], direction)
            print("single_channel_drift", drift(chunks[0], y, slice(None)), flush=True)
        chunks.append(y)
    return torch.cat(chunks)


@torch.inference_mode()
def main():
    meta = json.loads((ROOT / "inputs.json").read_text())
    assert digest(PACK / "SHA256SUMS") == meta["pack_manifest"]
    assert digest(Path("audit/matched.pt")) == meta["samples"]
    samples = torch.load("audit/matched.pt", weights_only=True)
    rows = [(s["kind"], s["ids"]) for s in samples]
    out = OUT / "split"
    out.mkdir()
    a, b, c = run(rows * 3, out, packed=Pack(PACK), probe=probe).chunk(3)
    assert torch.equal(a, load(ROOT / "candidate" / "final.st")["h"][: len(a)])
    ref = load(ROOT / "bf16" / "final.st")["h"][: len(a)]
    for name, p, q in [("membership", ref, b), ("one_channel", a, c)]:
        for role in ("observation", "assistant"):
            print(name, role, flush=True)
            compare(rows, p, q, out / f"{name}-{role}.json", [s[role] for s in samples])


if __name__ == "__main__":
    main()
