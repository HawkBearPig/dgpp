"""Test a shared layer's two visits under matched, independent downstream trajectories."""

import json
from pathlib import Path

import torch
from compare import compare
from loop_math import blend, gate
from model import CFG, PREFIX, feed, glm, layer, masks, read, routes
from pack import decode_pair, digest
from stream import batches, load, save
from visit_fit import OUT

TRACE = Path("audit/trace")
# B = BF16, U = uniform 4, S = selected down upgrades, R = remaining four
# A = selective gate/up with all downs at 5, X = Xylolabs region widths
FIRST = ("B", "U", "S", "R", "A", "X", "row-B", "row-U", "row-S")


def variants(block, meta):
    ex = block.mlp.experts
    experts = meta["experts"]
    sets = {
        "B": {
            e: (ex.gate_up_proj[e].T.clone(), ex.down_proj[e].T.clone())
            for e in experts
        }
    }
    for key, checksum in meta["files"].items():
        file = OUT / f"{key}.st"
        assert digest(file) == checksum
        tensors = load(file)
        sets[key] = {e: decode_pair(tensors, e) for e in experts}
    for e in experts:
        assert torch.equal(sets["4-4"][e][0], sets["4-5"][e][0])
    for k, low in [("S", "4-4"), ("R", "4-4"), ("A", "3.5-5")]:
        chosen = set(meta["upgrade"][low])
        assert len(chosen) == 4
        sets[k] = {
            e: sets["4-5" if ((e in chosen) != (k == "R")) else low][e] for e in experts
        }
    sets["U"] = sets["4-4"]
    sets["X"] = sets["3-3.5"]
    return sets


def apply(mlp, weights):
    for e, (u, v) in weights.items():
        mlp.experts.gate_up_proj[e].copy_(u.T)
        mlp.experts.down_proj[e].copy_(v.T)


def math_mode(name):
    return "fp32-row" if name.startswith("row-") else "native"


def downstream(rows, h, block, contexts, idx, kv, anchor):
    for sl, n in batches(rows):
        mask, window, pe = contexts[n]
        extra = {}
        if kv is not None:
            extra.update(
                loop_prefix_key_values=kv[sl][None, None].split([512, 64], dim=-1),
                loop_window_mask=window,
            )
        if kv is not None or not anchor:
            extra["prev_topk_indices"] = idx[sl, : min(n, 2048)][None]
        a, _, ix, _ = block.self_attn(
            block.input_layernorm(h[sl][None]),
            position_embeddings=pe,
            attention_mask=mask,
            **extra,
        )
        h[sl].add_(a[0])
        if kv is None and anchor:
            idx[sl, : min(n, 2048)].copy_(ix[0])
    return h


def mlp(block, h):
    x = block.post_attention_layernorm(h)
    _, w, idx = block.mlp.gate(x)
    return feed(block, h, x, routes(idx, w)), idx


@torch.inference_mode()
def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    meta = json.loads((OUT / "fit.json").read_text())
    assert digest(Path("audit/matched.pt")) == meta["samples"]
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
    assert all(not s[k][0] for s in samples for k in positions)
    rot = glm.GlmLoopRotaryEmbedding(CFG).cuda()
    contexts = {}
    for _, size in batches(rows):
        x = base[:size][None]
        contexts[size] = (*masks(x), rot(x, torch.arange(size, device="cuda")[None]))
    key = PREFIX + "norm.weight"
    top = read(
        [key]
        + [f"loop_region_gate_1_{c}.{p}" for c in (0, 1) for p in ("weight", "bias")]
    )
    norm = glm.GlmLoopRMSNorm(6144, CFG.rms_norm_eps)
    norm.weight = torch.nn.Parameter(top[key], requires_grad=False)

    def beta(h, c, name):
        return gate(
            h,
            top[f"loop_region_gate_1_{c}.weight"],
            top[f"loop_region_gate_1_{c}.bias"],
            math_mode(name),
        )

    # The first changed operation follows attention in the last layer of the
    # first visit. All first-visit KV and index banks are therefore identical.
    start = load(TRACE / "teacher25.st")["y"]
    first = load(TRACE / "teacher53.st")
    block = layer(53)
    sets = variants(block, meta)
    starts, betas, states = {}, {}, {}
    for name in FIRST:
        apply(block.mlp, sets[name[-1]])
        y, _ = mlp(block, first["h"])
        if name[-1] == "B":
            assert torch.equal(y, first["y"])
        z = blend(start, y, beta(start, 0, name), math_mode(name))
        starts[name] = z
        betas[name] = beta(z, 1, name)
        states[name] = z.clone()
    del block, first
    print("first visit verified", flush=True)
    banks = {}
    trace = {}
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
                name: torch.empty((n, 2048), dtype=torch.int32, device="cuda")
                for name in states
            }
        outputs = {}
        diag = {}
        for name, h in states.items():
            h = downstream(
                rows, h, block, contexts, bank if i < 54 else banks[name], kv, anchor
            )
            if i == 53 and name == "B":
                assert torch.equal(h, load(TRACE / "teacher81.st")["h"])
            options = [name[-1]]
            if name == "B":
                options += ["U", "S"]
            elif name in ("U", "S"):
                options += ["B"]
            for opt in options if i == 53 else [None]:
                label = name
                if i == 53:
                    label = name + opt
                    apply(block.mlp, sets[opt])
                y, ix = mlp(block, h)
                if i == 53:
                    y = blend(starts[name], y, betas[name], math_mode(name))
                outputs[label] = y
                if i in (26, 39, 53, 54, 62, 77):
                    if label in ("B", "BB", "row-B", "row-BB"):
                        gold = ix
                        target = y
                    match = (gold[:, :, None] == ix[:, None, :]).any(-1).float().mean(1)
                    change = (y.float() - target.float()).norm(
                        dim=-1
                    ) / target.float().norm(dim=-1).clamp_min(1e-12)
                    diag[label] = {
                        k: [float(match[m].mean()), float(change[m].mean())]
                        for k, m in positions.items()
                    }
        states = outputs
        if diag:
            trace[i] = diag
            (OUT / "drift.json").write_text(
                json.dumps(trace, indent=2, allow_nan=False)
            )
        del block, kv
        print(i, len(states), flush=True)
    assert torch.equal(norm(states["BB"]), base)
    print("exact BF16 control", flush=True)
    for name, h in states.items():
        states[name] = norm(h)
        assert torch.isfinite(states[name]).all()
    for name, y in states.items():
        save(
            OUT / f"out-{name}.st",
            h=y,
            ids=ids,
            lengths=torch.tensor([len(t) for _, t in rows]),
        )
    for name, y in states.items():
        refs = {"native": base}
        if name in ("row-UU", "row-SS"):
            refs["paired"] = states["row-BB"]
        for tag, gold in refs.items():
            for role in positions:
                path = OUT / f"{name}-{tag}-{role}.json"
                print(path, flush=True)
                compare(rows, gold, y, path, [s[role] for s in samples])
    print("complete", flush=True)


if __name__ == "__main__":
    main()
