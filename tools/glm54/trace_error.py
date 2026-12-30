"""Paired weight perturbation and fixed-router controls on matched dev prefixes."""

import json
from pathlib import Path

import torch
from compare import compare
from model import feed, routes
from pack import Pack, digest
from stream import load, run, save

ROOT = Path("audit/context-comparison")
OUT = Path("audit/trace")
PACK = Path("baseline4")


def perturb(w):
    # One adjacent representable BF16 value, symmetric direction, only layer 3.
    assert w.dtype == torch.bfloat16
    rng = torch.Generator(device=w.device).manual_seed(54)
    norm = torch.zeros(2, dtype=torch.float64, device=w.device)
    for a in w.split(4):
        direction = torch.randint(
            0, 2, a.shape, device=w.device, generator=rng, dtype=torch.int8
        )
        direction = direction.bfloat16().mul_(2).sub_(1).mul_(torch.inf)
        b = torch.nextafter(a, direction)
        norm[0] += a.float().square().sum()
        norm[1] += (a.float() - b.float()).square().sum()
        a.copy_(b)
    print("relative_down_error", float((norm[1] / norm[0]).sqrt()), flush=True)


def drift(a, b, mask):
    x, y = a[mask].float(), b[mask].float()
    diff = (x - y).norm(dim=-1) / x.norm(dim=-1).clamp_min(1e-12)
    return [diff.mean().item(), diff.median().item()]


class Probe:
    def __init__(self, mode, masks):
        self.mode = mode
        self.masks = masks
        self.records = []

    def __call__(self, step, i, block, h, x):
        ha, hb = h.chunk(2)
        xa, xb = x.chunk(2)
        _, wa, ia = block.mlp.gate(xa)
        _, wb, ib = block.mlp.gate(xb)
        path = OUT / f"teacher{step}.st"
        ya = feed(block, ha, xa, routes(ia, wa))
        if self.mode == "source":
            save(path, ids=ia, w=wa, y=ya, h=ha)
            teacher = ia
            if i == 3:
                perturb(block.mlp.experts.down_proj)
            yb = feed(block, hb, xb, routes(ib, wb))
            ref = ya
            pre = ha
            idx = ib
        else:
            gold = load(path)
            teacher = gold["ids"]
            ref = gold["y"]
            pre = gold["h"]
            idx = ia
            yb = feed(block, hb, xb, routes(teacher, gold["w"]))
        common = (teacher[:, :, None] == idx[:, None, :]).any(-1).float().mean(1)
        record = {"step": step, "layer": i}
        for role, mask in self.masks.items():
            record[role] = {
                "before_mlp": drift(pre, hb if self.mode == "source" else ha, mask),
                "after_mlp": drift(ref, yb if self.mode == "source" else ya, mask),
                "router_overlap": common[mask].mean().item(),
                "all_eight": (common[mask] == 1).float().mean().item(),
            }
            if self.mode == "packed":
                record[role]["fixed_router"] = drift(ref, yb, mask)
        self.records.append(record)
        with (OUT / (self.mode + ".jsonl")).open("a") as f:
            print(json.dumps(record, allow_nan=False), file=f)
        return torch.cat([ya, yb])


@torch.inference_mode()
def main():
    samples = torch.load("audit/matched.pt", weights_only=True)
    meta = json.loads((ROOT / "inputs.json").read_text())
    assert (
        digest(Path("audit/matched.pt")) == meta["samples"]
        and digest(PACK / "SHA256SUMS") == meta["pack_manifest"]
    )
    rows = [(s["kind"], s["ids"]) for s in samples]
    ids = torch.cat([t for _, t in rows])
    masks = {k: [s[k] for s in samples] for k in ("assistant", "observation")}
    # Hidden state at t predicts the target at t+1.
    positions = {
        k: torch.cat([torch.roll(m, -1) for m in ms]).cuda() for k, ms in masks.items()
    }
    assert all(not m[0] for ms in masks.values() for m in ms)
    OUT.mkdir()
    base = None
    for mode, prior, pack in [
        ("source", "bf16", None),
        ("packed", "candidate", Pack(PACK)),
    ]:
        probe = Probe(mode, positions)
        original = load(ROOT / prior / "final.st")
        assert torch.equal(ids, original["ids"][: len(ids)].cpu())
        if mode == "source":
            base = original["h"][: len(ids)].clone()
        a, b = run(rows + rows, OUT / mode, packed=pack, probe=probe).chunk(2)
        exact = torch.equal(a, original["h"][: len(ids)])
        print(mode, "control identical", exact, flush=True)
        if not exact:
            raise RuntimeError("Reference replay mismatch")
        for k, ms in masks.items():
            print(mode, k, flush=True)
            compare(rows, base, b, OUT / f"{mode}-{k}.json", ms)


if __name__ == "__main__":
    main()
