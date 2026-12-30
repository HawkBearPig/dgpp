"""Quantize only a suffix of routed layers, starting from the exact BF16 trajectory."""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from model import CFG, PREFIX, feed, glm, layer, masks, read, routes
from pack import Pack, digest
from stream import batches, load

ROOT = Path("audit")
TRACE = ROOT / "trace"
PRIOR = ROOT / "context-comparison"


@torch.inference_mode()
def main():
    samples = torch.load(ROOT / "matched.pt", weights_only=True)
    meta = json.loads((PRIOR / "inputs.json").read_text())
    pack = Pack(Path("baseline4"))
    assert digest(pack.folder / "SHA256SUMS") == meta["pack_manifest"]
    assert digest(ROOT / "matched.pt") == meta["samples"]
    rows = [(s["kind"], s["ids"]) for s in samples]
    tokens = torch.cat([s["ids"] for s in samples]).cuda()
    original = load(PRIOR / "bf16" / "final.st")
    assert torch.equal(original["ids"][: len(tokens)], tokens)
    ref = original["h"][: len(tokens)]
    norm = glm.GlmLoopRMSNorm(6144, CFG.rms_norm_eps)
    key = PREFIX + "norm.weight"
    top = read([key, "lm_head.weight"])
    norm.weight = torch.nn.Parameter(top[key], requires_grad=False)
    head = top["lm_head.weight"]
    assert torch.equal(norm(load(TRACE / "teacher105.st")["y"]), ref)
    rot = glm.GlmLoopRotaryEmbedding(CFG).cuda()
    contexts = {}
    for _, n in batches(rows):
        sample = ref[:n][None]
        contexts[n] = (
            masks(sample)[0],
            rot(sample, torch.arange(n, device="cuda")[None]),
        )
    # Store no uncompressed state for the suffix. Start at indexer anchors so
    # the suffix creates all its own sparse attention indices.
    states = {}
    for i in range(54, 78):
        block = layer(i, pack)
        anchor = CFG.indexer_types[i] == "full"
        gold = None
        if anchor or i == 77:
            gold = load(TRACE / f"teacher{i + 28}.st")["h"]
            states[i] = (gold.clone(), None)
        for start, (h, indices) in states.items():
            if anchor:
                indices = torch.empty((len(h), 2048), device="cuda", dtype=torch.int32)
            if i != start:
                for sl, n in batches(rows):
                    mask, pe = contexts[n]
                    a, _, idx, _kv = block.self_attn(
                        block.input_layernorm(h[sl][None]),
                        position_embeddings=pe,
                        attention_mask=mask,
                        prev_topk_indices=None if anchor else indices[sl][None],
                    )
                    h[sl].add_(a[0])
                    if anchor:
                        indices[sl].copy_(idx[0])
                    del a, idx, _kv
                # The BF16 prefix that starts at the preceding anchor must have
                # provided indices for subsequent shared layers.
            elif i < 77:
                prev = load(TRACE / f"teacher{i + 27}.st")["y"] if i > 54 else None
                if prev is None:
                    # Physical 54 follows a damped loop. Rebuild its input from
                    # the first-cycle output, the second-cycle gate and output.
                    gates = read(
                        [
                            f"loop_region_gate_1_{c}.{p}"
                            for c in (0, 1)
                            for p in ("weight", "bias")
                        ]
                    )
                    prev = load(TRACE / "teacher25.st")["y"]
                    for c, step in [(0, 53), (1, 81)]:
                        beta = F.linear(
                            F.rms_norm(prev, (6144,)),
                            gates[f"loop_region_gate_1_{c}.weight"],
                            gates[f"loop_region_gate_1_{c}.bias"],
                        ).sigmoid()
                        prev = prev + beta * (
                            load(TRACE / f"teacher{step}.st")["y"] - prev
                        )
                for sl, n in batches(rows):
                    mask, pe = contexts[n]
                    a, _, idx, _kv = block.self_attn(
                        block.input_layernorm(prev[sl][None]),
                        position_embeddings=pe,
                        attention_mask=mask,
                    )
                    assert torch.equal(prev[sl] + a[0], gold[sl]), (i, sl)
                    indices[sl].copy_(idx[0])
                    del a, idx, _kv
                del prev
            x = block.post_attention_layernorm(h)
            _, w, ids = block.mlp.gate(x)
            states[start] = (feed(block, h, x, routes(ids, w)), indices)
            del x, w, ids
        print("layer", i, flush=True)
        del block
    report = {}
    for start, (h, _) in states.items():
        out = norm(h)
        result = {}
        for role in ["observation", "assistant"]:
            sums = []
            for (sl, n), s in zip(batches(rows), samples, strict=True):
                ix = s[role].nonzero().flatten().cuda()
                assert ix.min() > 0
                totals = torch.zeros(5, dtype=torch.float64, device="cuda")
                for j in ix.split(256):
                    target = tokens[sl][j, None]
                    p, q = [
                        F.linear(v[sl][j - 1], head).float().log_softmax(-1)
                        for v in (ref, out)
                    ]
                    totals[0] += len(j)
                    totals[1] += (p.exp() * (p - q)).sum(-1).double().sum()
                    totals[2] += (p.argmax(1) == q.argmax(1)).sum()
                    totals[3] -= p.gather(1, target).double().sum()
                    totals[4] -= q.gather(1, target).double().sum()
                sums.append(totals.tolist())
            result[role] = sums
            n, k, a, _, _ = map(sum, zip(*sums))
            print(start, role, int(n), k / n, a / n, flush=True)
        report[start] = result
    (ROOT / "suffix.json").write_text(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
