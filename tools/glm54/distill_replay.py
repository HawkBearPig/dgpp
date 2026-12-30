"""Matched final-logit evaluation of calibration-only learned corrections on both visits."""

import json
from pathlib import Path

import torch
from compare import compare
from distill_capture import ROOT
from distill_objective import ARMS, adjust
from fit import hidden
from loop_math import blend, gate
from model import CFG, PREFIX, glm, layer, masks, read, routes
from pack import digest
from prop_replay import attn_hook
from stream import load, save
from visit_replay import OUT, TRACE, apply, downstream, mlp, variants

DEST = ROOT / "dev"


def local(block, h, params):
    x = block.post_attention_layernorm(h)
    _, w, ix = block.mlp.gate(x)
    ex = block.mlp.experts
    result = torch.zeros_like(h)
    for e, (idx, wt) in enumerate(routes(ix, w)):
        if not len(idx):
            continue
        z = hidden(x[idx], ex.gate_up_proj[e].T)
        y = z @ ex.down_proj[e].T
        if e in params:
            y = adjust(z, y, params[e])
        result.index_add_(0, idx, (y * wt[:, None]).to(x.dtype))
    return h + (result + block.mlp.shared_experts(x)), ix


def diagnostics(a, b, positions):
    error = (a.float() - b.float()).norm(dim=-1) / b.float().norm(dim=-1).clamp_min(
        1e-12
    )
    return {k: float(error[v].mean()) for k, v in positions.items()}


@torch.inference_mode()
def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    DEST.mkdir(exist_ok=True)
    manifest = json.loads((ROOT / "manifest.json").read_text())
    assert set(manifest) == set(ARMS)
    meta = json.loads((OUT / "fit.json").read_text())
    assert digest(Path("audit/matched.pt")) == meta["samples"]
    assert digest(Path("audit/native-v2.pt")) == meta["calibration"]
    samples = torch.load("audit/matched.pt", weights_only=True)
    rows = [(s["kind"], s["ids"]) for s in samples]
    ids = torch.cat([t for _, t in rows]).cuda()
    n = len(ids)
    ref = load(TRACE / "source/final.st")
    assert torch.equal(ref["ids"][:n], ids)
    base = ref["h"][:n]
    positions = {
        k: torch.cat([s[k].roll(-1) for s in samples]).cuda()
        for k in ("observation", "assistant")
    }
    assert all(not s[role][0] for s in samples for role in positions)
    rot = glm.GlmLoopRotaryEmbedding(CFG).cuda()
    contexts = {}
    for size in {len(t) for _, t in rows}:
        sample = base[:size][None]
        contexts[size] = (
            *masks(sample),
            rot(sample, torch.arange(size, device="cuda")[None]),
        )
    key = PREFIX + "norm.weight"
    top = read(
        [key]
        + [f"loop_region_gate_1_{c}.{p}" for c in (0, 1) for p in ("weight", "bias")]
    )
    norm = glm.GlmLoopRMSNorm(6144, CFG.rms_norm_eps)
    norm.weight = torch.nn.Parameter(top[key], requires_grad=False)

    def beta(h, c):
        return gate(
            h,
            top[f"loop_region_gate_1_{c}.weight"],
            top[f"loop_region_gate_1_{c}.bias"],
            "native",
        )

    params = {"B": {}, "SS": {}}
    for name in ARMS:
        path = ROOT / f"{name}.st"
        assert digest(path) == manifest[name]
        flat = load(path)
        params[name] = {
            e: {k.split(".")[1]: t for k, t in flat.items() if k.startswith(f"{e}.")}
            for e in meta["experts"]
        }
        assert all("gain" in p for p in params[name].values())
    block = layer(53)
    sets = variants(block, meta)
    origin = load(TRACE / "teacher25.st")["y"]
    before = load(TRACE / "teacher53.st")
    b = beta(origin, 0)
    starts = {}
    for name, p in params.items():
        apply(block.mlp, sets["B" if name == "B" else "S"])
        y, _ = local(block, before["h"], p)
        if name == "B":
            assert torch.equal(y, before["y"])
        starts[name] = blend(origin, y, b, "native")
    betas = {k: beta(h, 1) for k, h in starts.items()}
    states = {k: h.clone() for k, h in starts.items()}
    drift = {
        "entry": {k: diagnostics(h, starts["B"], positions) for k, h in starts.items()}
    }
    del block, before
    print("entry", drift, flush=True)
    for i in range(26, 78):
        block = layer(i)
        anchor = CFG.indexer_types[i] == "full"
        kv = None
        if i < 54:
            kv = load(TRACE / "source" / f"kv{i}.st")["kv"][:n]
            if anchor:
                bank = load(TRACE / "source" / f"index{i}.st")["ids"][:n].int()
        elif anchor:
            banks = {
                k: torch.empty((n, 2048), device="cuda", dtype=torch.int32)
                for k in states
            }
        outputs = {}
        log = i in (26, 27, 30, 39, 53, 54, 55, 62, 77)
        report = {}
        for name, h in states.items():
            if log:
                buff = []
                hook = block.self_attn.register_forward_hook(attn_hook(buff))
            downstream(
                rows, h, block, contexts, bank if i < 54 else banks[name], kv, anchor
            )
            if log:
                hook.remove()
                attn = torch.cat(buff)
            if i == 53:
                apply(block.mlp, sets["B" if name == "B" else "S"])
                y, ix = local(block, h, {} if name == "first" else params[name])
                y = blend(starts[name], y, betas[name], "native")
            else:
                y, ix = mlp(block, h)
            outputs[name] = y
            if log:
                if name == "B":
                    teacher_a, teacher_ix = attn, ix
                match = (ix[:, :, None] == teacher_ix[:, None, :]).any(2)
                report[name] = {
                    "hidden": diagnostics(y, outputs["B"], positions),
                    "attention": diagnostics(attn, teacher_a, positions),
                    "misses": {k: int((~match[v]).sum()) for k, v in positions.items()},
                }
        if log:
            drift[str(i)] = report
            (DEST / "drift.json").write_text(
                json.dumps(drift, indent=2, allow_nan=False)
            )
        states = outputs
        del block, kv
        print(i, flush=True)
    assert torch.equal(norm(states["B"]), base)
    assert torch.equal(norm(states["SS"]), load(OUT / "out-SS.st")["h"])
    print("exact BF16 and SS controls", flush=True)
    for name, h in states.items():
        y = norm(h)
        assert torch.isfinite(y).all()
        save(
            DEST / f"out-{name}.st",
            h=y,
            ids=ids,
            lengths=torch.tensor([len(t) for _, t in rows]),
        )
        for role in positions:
            compare(
                rows, base, y, DEST / f"{name}-{role}.json", [s[role] for s in samples]
            )
    print("complete", flush=True)


if __name__ == "__main__":
    main()
