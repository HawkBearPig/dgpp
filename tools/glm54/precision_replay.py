"""Replay both loop gates and residual blends under alternative arithmetic."""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from compare import compare
from loop_math import MODES, blend, gate
from loop_suffix import mlp
from model import CFG, PREFIX, glm, layer, masks, read
from pack import Pack, digest
from stream import batches, load, run


@torch.inference_mode()
def replay(kind):
    root = Path("audit")
    trace = root / "trace"
    samples = torch.load(root / "matched.pt", weights_only=True)
    rows = [(s["kind"], s["ids"]) for s in samples]
    ids = torch.cat([ids for _, ids in rows]).cuda()
    n = len(ids)
    out = root / "precision"
    out.mkdir(exist_ok=True)
    meta = json.loads((root / "context-comparison/inputs.json").read_text())
    assert digest(root / "matched.pt") == meta["samples"]
    assert digest(Path("baseline4/SHA256SUMS")) == meta["pack_manifest"]
    pack = Pack(Path("baseline4")) if kind == "packed" else None
    ref = load(trace / "source/final.st")
    assert torch.equal(ref["ids"][:n], ids)
    base = ref["h"][:n]
    rotary = glm.GlmLoopRotaryEmbedding(CFG).cuda()
    contexts = {}
    for _, size in batches(rows):
        x = base[:size][None]
        contexts[size] = (*masks(x), rotary(x, torch.arange(size, device="cuda")[None]))
    key = PREFIX + "norm.weight"
    top = read(
        [key]
        + [f"loop_region_gate_1_{c}.{p}" for c in (0, 1) for p in ("weight", "bias")]
    )
    norm = glm.GlmLoopRMSNorm(6144, CFG.rms_norm_eps)
    norm.weight = torch.nn.Parameter(top[key], requires_grad=False)

    def beta(h, c, mode):
        return gate(
            h,
            top[f"loop_region_gate_1_{c}.weight"],
            top[f"loop_region_gate_1_{c}.bias"],
            mode,
        )

    if pack is None:
        start = load(trace / "teacher25.st")["y"][:n]
        finish = load(trace / "teacher53.st")["y"][:n]
        bank = trace / "source"
        expected = base
    else:
        captured = {}

        def capture(step, i, block, h, x):
            y = mlp(block, h)
            if step in (25, 53):
                captured[step] = y.clone()
            return y

        bank = out / "prefix"
        run(rows, bank, packed=pack, limit=54, probe=capture)
        start, finish = captured[25], captured[53]
        original = load(trace / "packed/final.st")
        assert torch.equal(ids, original["ids"][:n])
        expected = original["h"][:n]
    print(
        kind,
        "epsilon matches",
        [
            (
                eps,
                torch.equal(
                    F.rms_norm(start, (6144,)), F.rms_norm(start, (6144,), eps=eps)
                ),
            )
            for eps in (torch.finfo(torch.float32).eps, torch.finfo(start.dtype).eps)
        ],
    )
    gates = [beta(start, 0, m) for m in MODES]
    starts = [blend(start, finish, b, m) for b, m in zip(gates, MODES, strict=True)]
    betas = [beta(h, 1, m) for h, m in zip(starts, MODES, strict=True)]
    for m, b, h in zip(MODES, gates, starts, strict=True):
        print(
            kind,
            m,
            "gate mean abs delta",
            float((b.float() - gates[0].float()).abs().mean()),
            "changed rows",
            int((h != starts[0]).any(1).sum()),
        )
    states = [h.clone() for h in starts]
    for i in range(26, 78):
        block = layer(i, pack)
        anchor = CFG.indexer_types[i] == "full"
        if anchor:
            if i < 54:
                idx = load(bank / f"index{i}.st")["ids"][:n].int()
                banks = [idx] * len(states)
            else:
                banks = [
                    torch.empty((n, 2048), device="cuda", dtype=torch.int32)
                    for _ in states
                ]
        if i < 54:
            kv = load(bank / f"kv{i}.st")["kv"][:n]
        for arm, h in enumerate(states):
            for sl, size in batches(rows):
                mask, window, pe = contexts[size]
                extra = {}
                if i < 54:
                    extra.update(
                        loop_prefix_key_values=kv[sl][None, None].split(
                            [512, 64], dim=-1
                        ),
                        loop_window_mask=window,
                    )
                if i < 54 or not anchor:
                    extra["prev_topk_indices"] = banks[arm][sl, : min(size, 2048)][None]
                a, _, indices, _ = block.self_attn(
                    block.input_layernorm(h[sl][None]),
                    position_embeddings=pe,
                    attention_mask=mask,
                    **extra,
                )
                h[sl].add_(a[0])
                if i >= 54 and anchor:
                    banks[arm][sl, : min(size, 2048)].copy_(indices[0])
            y = mlp(block, h)
            if i == 53:
                y = blend(starts[arm], y, betas[arm], MODES[arm])
            states[arm] = y
        del block
        print(i, flush=True)
    assert torch.equal(norm(states[0]), expected)
    print(kind, "exact control", flush=True)
    for m, h in zip(MODES, states, strict=True):
        y = norm(h)
        assert torch.isfinite(y).all()
        refs = {"teacher": base}
        if kind == "source":
            torch.save(y.cpu(), out / f"{m}.pt")
        elif m != "native":
            refs["paired"] = torch.load(out / f"{m}.pt", weights_only=True).cuda()
        for name, reference in refs.items():
            for role in ("observation", "assistant"):
                path = out / f"{kind}-{m}-{name}-{role}.json"
                print(path, flush=True)
                compare(rows, reference, y, path, [s[role] for s in samples])


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    for kind in ("source", "packed"):
        replay(kind)
