"""Resume at the saved first layer-53 attention output after verifying the prefix."""

import json
from functools import lru_cache
from pathlib import Path

import torch
from distill_capture import BANK, ROOT
from loop_math import blend, gate
from model import CFG, glm, layer, masks, read
from pack import digest
from stream import load, save
from visit_replay import OUT, apply, downstream, mlp, variants
from xy_pilot import inputs


@torch.inference_mode()
def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    rows, _, _ = inputs()
    ids = torch.cat([t for _, t in rows])
    assert torch.equal(ids.cpu(), load(ROOT / "inputs.st")["ids"].cpu())
    meta = json.loads((OUT / "fit.json").read_text())
    assert digest(ROOT.parent / "native-v2.pt") == meta["calibration"]
    h = load(ROOT / "before53.st")["h"]
    assert torch.equal(*h.chunk(2))
    block = layer(53)
    x = block.post_attention_layernorm(h.chunk(2)[0])
    assert torch.equal(x, load(Path("audit/xy-loop/first53.st"))["x"][: len(ids)])
    sets = variants(block, meta)
    pieces = []
    for j, name in enumerate(["B", "S"]):
        apply(block.mlp, sets[name])
        pieces.append(mlp(block, h.chunk(2)[j])[0])
    y = torch.cat(pieces)
    save(ROOT / "after53.st", y=y)
    del block
    top = read(
        [f"loop_region_gate_1_{c}.{p}" for c in (0, 1) for p in ("weight", "bias")]
    )

    def beta(z, c):
        return gate(
            z,
            top[f"loop_region_gate_1_{c}.weight"],
            top[f"loop_region_gate_1_{c}.bias"],
            "native",
        )

    origin = load(ROOT / "after25.st")["y"]
    assert torch.equal(*origin.chunk(2))
    start = blend(origin, y, beta(origin, 0), "native")
    b = beta(start, 1)
    h = start.clone()
    rot = glm.GlmLoopRotaryEmbedding(CFG).cuda()

    @lru_cache(maxsize=4)
    def ctx(n):
        sample = start[:n][None]
        return (*masks(sample), rot(sample, torch.arange(n, device="cuda")[None]))

    class Contexts:
        def __getitem__(self, n):
            return ctx(n)

    print("prefix verified", flush=True)
    for i in range(26, 54):
        block = layer(i)
        anchor = CFG.indexer_types[i] == "full"
        if anchor:
            ix = load(BANK / f"index{i}.st")["ids"].int()
            assert torch.equal(*ix.chunk(2))
        kv = load(BANK / f"kv{i}.st")["kv"]
        assert torch.equal(*kv.chunk(2))
        downstream(rows + rows, h, block, Contexts(), ix, kv, anchor)
        if i == 53:
            save(ROOT / "before81.st", h=h)
        h = torch.cat([mlp(block, z)[0] for z in h.chunk(2)])
        del block, kv
        print(i, flush=True)
    save(ROOT / "after81.st", y=h)
    save(ROOT / "exit.st", h=blend(start, h, b, "native"))
    print("calibration trajectories ready", flush=True)


if __name__ == "__main__":
    main()
