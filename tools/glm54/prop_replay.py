"""One matched layer-major replay for propagation controls and memory-bounded mitigations."""

import json
from pathlib import Path

import torch
from compare import compare
from fit import hidden
from loop_math import blend, gate
from model import CFG, PREFIX, feed, glm, layer, masks, read, routes
from pack import decode_pair, digest
from prop_fit import RESULT
from stream import batches, load
from visit_replay import OUT, TRACE, apply, downstream, mlp, variants


def corrected(block, h, weights, factors, rank):
    x = block.post_attention_layernorm(h)
    _, w, ix = block.mlp.gate(x)
    pairs = routes(ix, w)
    routed = torch.zeros_like(x)
    ex = block.mlp.experts
    for e, (idx, wt) in enumerate(pairs):
        if not len(idx):
            continue
        z = hidden(x[idx], ex.gate_up_proj[e].T)
        y = z @ ex.down_proj[e].T
        if e in weights:
            a = factors[f"{e}.left"][:, :rank].contiguous()
            b = factors[f"{e}.right"][:rank].contiguous()
            y = y + ((z @ a) @ b)
        routed.index_add_(0, idx, (y * wt[:, None]).to(x.dtype))
    return h + (routed + block.mlp.shared_experts(x))


def attn_hook(buffer):
    def capture(module, inputs, outputs):
        buffer.append(outputs[0][0].clone())

    return capture


@torch.inference_mode()
def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    manifest = json.loads((RESULT / "manifest.json").read_text())
    for name, sha in manifest.items():
        assert digest((OUT if name == "fit.json" else RESULT) / name) == sha
    meta = json.loads((OUT / "fit.json").read_text())
    assert digest(Path("audit/matched.pt")) == meta["samples"]
    samples = torch.load("audit/matched.pt", weights_only=True)
    rows = [(s["kind"], s["ids"]) for s in samples]
    ids = torch.cat([t for _, t in rows]).cuda()
    n = len(ids)
    masks_by_role = {
        role: torch.cat([s[role].roll(-1) for s in samples]).cuda()
        for role in ("observation", "assistant")
    }
    assert all(not s[role][0] for s in samples for role in masks_by_role)
    ref = load(TRACE / "source/final.st")
    assert torch.equal(ref["ids"][:n], ids)
    base = ref["h"][:n]
    rotary = glm.GlmLoopRotaryEmbedding(CFG).cuda()
    contexts = {}
    for _, size in batches(rows):
        sample = base[:size][None]
        contexts[size] = (
            *masks(sample),
            rotary(sample, torch.arange(size, device="cuda")[None]),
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

    block = layer(53)
    sets = variants(block, meta)
    for name in ("q6", "q8"):
        raw = load(RESULT / (name + ".st"))
        sets[name] = {e: decode_pair(raw, e) for e in meta["experts"]}
    factors = load(RESULT / "rank.st")
    origin = load(TRACE / "teacher25.st")["y"]
    before = load(TRACE / "teacher53.st")
    h = before["h"]
    b = beta(origin, 0)
    starts = {}
    for name in ("B", "S", "r8", "r16", "q6", "q8"):
        ws = sets.get(name, sets["S"])
        apply(block.mlp, ws)
        if name.startswith("r"):
            y = corrected(block, h, ws, factors, int(name[1:]))
        else:
            y, _ = mlp(block, h)
            if name == "B":
                assert torch.equal(y, before["y"])
            if name == "S":
                assert torch.equal(y, corrected(block, h, {}, factors, 0))
        starts[name] = blend(origin, y, b, "native")
    # These arms change only the second cycle. Coda layers are always free.
    for name in ("attn", "router", "both", "ids", "coeff"):
        starts[name] = starts["S"]
    del block, before, h
    beta2 = {k: beta(v, 1) for k, v in starts.items()}
    states = {k: v.clone() for k, v in starts.items()}
    trace = {}

    def record(step, arm, y, teacher, idx=None, gold=None):
        rel = (y.float() - teacher.float()).norm(dim=-1) / teacher.float().norm(
            dim=-1
        ).clamp_min(1e-12)
        overlap = (
            None
            if idx is None
            else (idx[:, :, None] == gold[:, None, :]).any(-1).float().mean(1)
        )
        trace.setdefault(step, {})[arm] = {
            role: {
                "rms": float(rel[m].mean()),
                "overlap": float(overlap[m].mean()) if overlap is not None else None,
            }
            for role, m in masks_by_role.items()
        }

    for name, y in starts.items():
        record("entry", name, y, starts["B"])
    print("entry", trace["entry"], flush=True)
    for i in range(26, 78):
        block = layer(i)
        anchor = CFG.indexer_types[i] == "full"
        repeated = i < 54
        kv = None
        if repeated:
            kv = load(TRACE / "source" / f"kv{i}.st")["kv"][:n]
            if anchor:
                bank = load(TRACE / "source" / f"index{i}.st")["ids"][:n].int()
        elif anchor:
            banks = {
                k: torch.empty((n, 2048), dtype=torch.int32, device="cuda")
                for k in states
            }
        outputs = {}
        captured = []
        teacher_scores = None
        for name, h in states.items():
            if repeated and name == "B":
                hook = block.self_attn.register_forward_hook(attn_hook(captured))
            if repeated and name in ("attn", "both"):
                for (sl, _), a in zip(batches(rows), captured, strict=True):
                    h[sl].add_(a)
            else:
                downstream(
                    rows,
                    h,
                    block,
                    contexts,
                    bank if repeated else banks[name],
                    kv,
                    anchor,
                )
            if repeated and name == "B":
                hook.remove()
            x = block.post_attention_layernorm(h)
            scores, w, ix = block.mlp.gate(x)
            if name == "B":
                tg, tw = ix, w
            used_ix, used_w = ix, w
            if repeated and name in ("router", "both"):
                used_ix, used_w = tg, tw
            elif repeated and name == "ids":
                used_ix = tg
                selected = scores.float().sigmoid().gather(1, tg)
                used_w = (
                    selected
                    / (selected.sum(-1, keepdim=True) + 1e-20)
                    * CFG.routed_scaling_factor
                ).to(w.dtype)
            elif repeated and name == "coeff":
                # Keep the candidate's expert set, evaluate the BF16 router on those IDs.
                selected = teacher_scores.gather(1, ix)
                used_w = (
                    selected
                    / (selected.sum(-1, keepdim=True) + 1e-20)
                    * CFG.routed_scaling_factor
                ).to(w.dtype)
            if repeated and name == "B":
                teacher_scores = scores.float().sigmoid()
                selected = teacher_scores.gather(1, tg)
                assert torch.equal(
                    (
                        selected
                        / (selected.sum(-1, keepdim=True) + 1e-20)
                        * CFG.routed_scaling_factor
                    ).to(w.dtype),
                    tw,
                )
            if i == 53:
                apply(
                    block.mlp,
                    sets[name]
                    if name in ("q6", "q8")
                    else sets["S"]
                    if name in ("r8", "r16")
                    else sets["B"],
                )
            y = feed(block, h, x, routes(used_ix, used_w))
            if i == 53:
                y = blend(starts[name], y, beta2[name], "native")
            outputs[name] = y
            if i == 53 and name == "S":
                apply(block.mlp, sets["S"])
                sy = feed(block, h, x, routes(ix, w))
                outputs["SS"] = blend(starts[name], sy, beta2[name], "native")
            if i in (26, 30, 34, 39, 45, 50, 53, 54, 62, 70, 77):
                record(str(i), name, y, outputs["B"], ix, tg)
        states = outputs
        del block, kv
        (RESULT / "drift.json").write_text(json.dumps(trace, allow_nan=False))
        print(i, flush=True)
    for arm, prior in [("B", "BB"), ("S", "SB"), ("SS", "SS")]:
        assert torch.equal(norm(states[arm]), load(OUT / f"out-{prior}.st")["h"]), arm
        print("exact", arm, flush=True)
    for name, h in states.items():
        y = norm(h)
        assert torch.isfinite(y).all()
        for role in masks_by_role:
            path = RESULT / f"{name}-{role}.json"
            print(path, flush=True)
            compare(rows, base, y, path, [s[role] for s in samples])
    print("complete", flush=True)


if __name__ == "__main__":
    main()
